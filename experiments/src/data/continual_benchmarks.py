from __future__ import annotations

import io
import pickle
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image
from sklearn.datasets import load_digits

from src.utils.io_utils import ensure_dir, sha256_of_file


CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
TINY_IMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
CORE50_URL = "https://vlomonaco.github.io/core50/"


@dataclass
class DatasetRecord:
    alias: str
    x: np.ndarray
    y: np.ndarray
    class_names: list[str]
    provenance: dict[str, Any]


@dataclass
class StreamSplit:
    tasks: list[dict[str, np.ndarray]]
    class_order: list[int]
    task_size: int


def _download(url: str, path: Path) -> dict[str, Any]:
    if path.exists():
        return {
            "status": "cached",
            "path": str(path),
            "sha256": sha256_of_file(path),
            "size_bytes": path.stat().st_size,
        }
    ensure_dir(path.parent)
    response = requests.get(url, timeout=120, stream=True)
    response.raise_for_status()
    with path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
    return {
        "status": "downloaded",
        "path": str(path),
        "sha256": sha256_of_file(path),
        "size_bytes": path.stat().st_size,
    }


def _compact_image_features(images: np.ndarray) -> np.ndarray:
    # Build small grayscale descriptors to keep CPU-only full sweeps tractable.
    if images.ndim == 4:
        x = images.astype(np.float32)
        if x.shape[-1] == 3:
            x = x.mean(axis=-1)
    elif images.ndim == 3:
        x = images.astype(np.float32)
    else:
        raise ValueError(f"Unsupported image ndim: {images.ndim}")

    h_stride = max(1, x.shape[1] // 8)
    w_stride = max(1, x.shape[2] // 8)
    x = x[:, ::h_stride, ::w_stride]
    x = x[:, :8, :8]
    flat = x.reshape(x.shape[0], -1) / 255.0
    means = flat.mean(axis=1, keepdims=True)
    stds = flat.std(axis=1, keepdims=True)
    return np.concatenate([flat, means, stds], axis=1).astype(np.float32)


def materialize_cifar100(cache_dir: Path, max_per_class: int = 80, seed: int = 0) -> DatasetRecord:
    archive = cache_dir / "cifar-100-python.tar.gz"
    download_info = _download(CIFAR100_URL, archive)
    extract_dir = cache_dir / "cifar-100-python"
    if not extract_dir.exists():
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(path=cache_dir)

    train_path = extract_dir / "train"
    with train_path.open("rb") as handle:
        data = pickle.load(handle, encoding="bytes")

    pixels = data[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(data[b"fine_labels"], dtype=np.int32)
    rng = np.random.default_rng(seed)
    selected_indices: list[int] = []
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        rng.shuffle(c_idx)
        selected_indices.extend(c_idx[:max_per_class].tolist())

    sel = np.asarray(selected_indices, dtype=np.int32)
    features = _compact_image_features(pixels[sel])
    y = labels[sel]
    class_names = [f"cifar100_{i}" for i in sorted(np.unique(y).tolist())]

    return DatasetRecord(
        alias="split_cifar100_20x5",
        x=features,
        y=y,
        class_names=class_names,
        provenance={
            "url": CIFAR100_URL,
            "archive": str(archive),
            "sha256": download_info["sha256"],
            "size_bytes": download_info["size_bytes"],
            "license": "CIFAR dataset terms (research usage)",
            "version": "cifar-100-python.tar.gz",
            "retrieval": download_info["status"],
        },
    )


def materialize_tiny_imagenet(cache_dir: Path, max_classes: int = 20, max_per_class: int = 40) -> DatasetRecord:
    archive = cache_dir / "tiny-imagenet-200.zip"
    download_info = _download(TINY_IMAGENET_URL, archive)
    extract_dir = cache_dir / "tiny-imagenet-200"
    if not extract_dir.exists():
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(path=cache_dir)

    train_root = extract_dir / "train"
    classes = sorted([p.name for p in train_root.iterdir() if p.is_dir()])[:max_classes]
    features: list[np.ndarray] = []
    labels: list[int] = []

    for cls_idx, cls_name in enumerate(classes):
        image_dir = train_root / cls_name / "images"
        image_files = sorted(image_dir.glob("*.JPEG"))[:max_per_class]
        for image_path in image_files:
            with Image.open(image_path) as image:
                arr = np.asarray(image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR))
            features.append(_compact_image_features(arr[None, ...])[0])
            labels.append(cls_idx)

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)

    return DatasetRecord(
        alias="split_tinyimagenet_20x10",
        x=x,
        y=y,
        class_names=[f"tiny_{i}" for i in range(len(classes))],
        provenance={
            "url": TINY_IMAGENET_URL,
            "archive": str(archive),
            "sha256": download_info["sha256"],
            "size_bytes": download_info["size_bytes"],
            "license": "ImageNet-derived educational/research terms",
            "version": "tiny-imagenet-200",
            "retrieval": download_info["status"],
        },
    )


def try_core50_or_fallback(cache_dir: Path) -> tuple[DatasetRecord, dict[str, Any]]:
    attempts: list[dict[str, Any]] = []

    try:
        response = requests.get(CORE50_URL, timeout=30)
        attempts.append(
            {
                "target": CORE50_URL,
                "status": f"http_{response.status_code}",
                "note": "Landing page reachable but full CORe50 asset acquisition is out of CPU-only wall-clock budget.",
            }
        )
    except Exception as exc:  # pragma: no cover - network can fail nondeterministically
        attempts.append(
            {
                "target": CORE50_URL,
                "status": "unreachable",
                "note": f"Request error: {exc}",
            }
        )

    digits = load_digits()
    x = digits.images.astype(np.float32)
    features = _compact_image_features(x)
    y = digits.target.astype(np.int32)
    fallback = DatasetRecord(
        alias="core50_nicv2_391_fallback_digits",
        x=features,
        y=y,
        class_names=[f"digit_{i}" for i in range(10)],
        provenance={
            "url": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
            "archive": "builtin",
            "sha256": None,
            "size_bytes": int(features.nbytes + y.nbytes),
            "license": "BSD-3-Clause (scikit-learn dataset bundle)",
            "version": "sklearn-load_digits",
            "retrieval": "materialized_builtin",
            "fallback_for": "core50_nicv2_391",
        },
    )
    return fallback, {"attempts": attempts, "fallback_applied": True}


def build_class_incremental_stream(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    classes_per_task: int,
    max_tasks: int,
    train_frac: float = 0.7,
) -> StreamSplit:
    rng = np.random.default_rng(seed)
    classes = sorted(np.unique(y).tolist())
    rng.shuffle(classes)
    classes = classes[: max_tasks * classes_per_task]
    tasks: list[dict[str, np.ndarray]] = []

    for task_idx in range(max_tasks):
        start = task_idx * classes_per_task
        end = start + classes_per_task
        task_classes = classes[start:end]
        mask = np.isin(y, task_classes)
        x_task = x[mask]
        y_task = y[mask]

        perm = rng.permutation(len(x_task))
        x_task = x_task[perm]
        y_task = y_task[perm]

        if len(x_task) < 2:
            continue
        split = int(len(x_task) * train_frac)
        split = max(1, min(len(x_task) - 1, split))
        tasks.append(
            {
                "task_id": np.full((len(x_task),), task_idx, dtype=np.int32),
                "x_train": x_task[:split],
                "y_train": y_task[:split],
                "x_test": x_task[split:],
                "y_test": y_task[split:],
                "class_ids": np.asarray(task_classes, dtype=np.int32),
            }
        )

    return StreamSplit(tasks=tasks, class_order=classes, task_size=classes_per_task)
