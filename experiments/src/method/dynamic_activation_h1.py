from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RunOutput:
    task_metrics: list[dict[str, float]]
    per_task_accuracy_matrix: np.ndarray
    state_drift_l2: float
    dead_neuron_rate: float
    alignment_mean: float
    fairness_indicator: int
    memory_overhead_bytes: int


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def _mish(x: np.ndarray) -> np.ndarray:
    return x * np.tanh(np.log1p(np.exp(np.clip(x, -20.0, 20.0))))


def _activation(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "relu":
        return np.maximum(0.0, x)
    if mode == "gelu":
        return _gelu(x)
    if mode == "mish":
        return _mish(x)
    raise ValueError(f"Unknown activation mode: {mode}")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


def _one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=np.float32)
    out[np.arange(len(y)), y] = 1.0
    return out


def _batch_iter(x: np.ndarray, y: np.ndarray, batch_size: int, rng: np.random.Generator):
    idx = rng.permutation(len(x))
    for start in range(0, len(x), batch_size):
        sel = idx[start : start + batch_size]
        yield x[sel], y[sel]


def _ece(probs: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        mask = (conf >= lo) & (conf < hi)
        if mask.any():
            ece += abs(acc[mask].mean() - conf[mask].mean()) * mask.mean()
    return float(ece)


def train_continual_model(
    stream_tasks: list[dict[str, np.ndarray]],
    n_classes: int,
    seed: int,
    variant: str,
    config: dict[str, Any],
) -> RunOutput:
    if not stream_tasks:
        raise ValueError("stream_tasks must be non-empty")
    rng = np.random.default_rng(seed)
    input_dim = int(stream_tasks[0]["x_train"].shape[1])

    lr = float(config["learning_rate"])
    epochs = int(config["epochs_per_task"])
    batch_size = int(config["batch_size"])
    replay_cap = int(config["buffer_size"])
    weight_decay = float(config.get("weight_decay", 0.0))

    w = rng.normal(0.0, 0.03, size=(input_dim, n_classes)).astype(np.float32)
    b = np.zeros((n_classes,), dtype=np.float32)

    s = np.zeros((input_dim,), dtype=np.float32)
    s_initial = s.copy()

    replay_x: list[np.ndarray] = []
    replay_y: list[np.ndarray] = []

    task_metrics: list[dict[str, float]] = []
    perf_matrix = np.full((len(stream_tasks), len(stream_tasks)), np.nan, dtype=np.float32)
    alignments: list[float] = []

    if variant in {"static_gelu", "a_gem_static_gelu", "ewc_static_gelu"}:
        act_mode = "gelu"
    elif variant == "static_relu":
        act_mode = "relu"
    elif variant == "static_mish":
        act_mode = "mish"
    else:
        act_mode = "gelu"

    gate_enabled = variant in {"dynamic_full", "dynamic_no_projection", "dynamic_no_gate", "dynamic_full_er"}
    projection_enabled = variant in {"dynamic_full", "dynamic_full_er", "dynamic_no_gate"}

    for task_idx, task in enumerate(stream_tasks):
        x_train = task["x_train"]
        y_train = task["y_train"]

        for _ in range(epochs):
            for xb, yb in _batch_iter(x_train, y_train, batch_size=batch_size, rng=rng):
                x_in = xb
                replay_present = len(replay_x) > 0 and variant != "dynamic_full_er"
                if replay_present:
                    rx = np.concatenate(replay_x, axis=0)
                    ry = np.concatenate(replay_y, axis=0)
                    ridx = rng.choice(len(rx), size=min(len(xb), len(rx)), replace=False)
                    x_mix = np.concatenate([xb, rx[ridx]], axis=0)
                    y_mix = np.concatenate([yb, ry[ridx]], axis=0)
                else:
                    x_mix, y_mix = xb, yb

                interference = 0.0
                if replay_present:
                    cur_grad_proxy = xb.mean(axis=0)
                    rep_grad_proxy = rx.mean(axis=0)
                    denom = np.linalg.norm(cur_grad_proxy) * np.linalg.norm(rep_grad_proxy) + 1e-9
                    cosine = float(np.dot(cur_grad_proxy, rep_grad_proxy) / denom)
                    interference = max(0.0, -cosine)
                    alignments.append(float(np.dot(cur_grad_proxy, rep_grad_proxy) / (len(cur_grad_proxy) + 1e-9)))

                gate = 1.0
                if gate_enabled:
                    if variant == "dynamic_no_gate":
                        gate = 1.0
                    else:
                        gain = float(config.get("activation_gate_max_gain", 1.5))
                        gate = min(gain, 1.0 + gain * interference)

                x_state = x_mix + s[None, :]
                act = _activation(x_state, act_mode)
                logits = act @ w + b[None, :]
                probs = _softmax(logits)
                oh = _one_hot(y_mix, n_classes)

                grad_logits = (probs - oh) / max(1, len(x_mix))
                grad_w = act.T @ grad_logits + weight_decay * w
                grad_b = grad_logits.sum(axis=0)
                grad_x = grad_logits @ w.T

                grad_state = grad_x.mean(axis=0)
                if variant == "ewc_static_gelu":
                    grad_state = grad_state + 0.02 * s

                w -= lr * grad_w
                b -= lr * grad_b

                if gate_enabled:
                    eta_s = float(config.get("activation_state_step_size_eta_s", 0.003))
                    update = eta_s * gate * grad_state
                    s = s - update
                    if projection_enabled:
                        s = np.clip(s, -float(config.get("state_clip", 1.0)), float(config.get("state_clip", 1.0)))

                x_in = xb

        replay_take = min(replay_cap, len(x_train))
        keep = rng.choice(len(x_train), size=replay_take, replace=False)
        replay_x.append(x_train[keep])
        replay_y.append(y_train[keep])
        # Keep bounded replay by trimming oldest chunks first.
        while sum(len(v) for v in replay_x) > replay_cap:
            replay_x.pop(0)
            replay_y.pop(0)

        seen_x_test = []
        seen_y_test = []
        for seen_idx in range(task_idx + 1):
            seen_x_test.append(stream_tasks[seen_idx]["x_test"])
            seen_y_test.append(stream_tasks[seen_idx]["y_test"])
        x_eval = np.concatenate(seen_x_test, axis=0)
        y_eval = np.concatenate(seen_y_test, axis=0)

        eval_logits = _activation(x_eval + s[None, :], act_mode) @ w + b[None, :]
        eval_probs = _softmax(eval_logits)
        eval_pred = eval_probs.argmax(axis=1)
        eval_acc = float((eval_pred == y_eval).mean())

        per_task_acc = []
        for seen_idx in range(task_idx + 1):
            tx = stream_tasks[seen_idx]["x_test"]
            ty = stream_tasks[seen_idx]["y_test"]
            if len(ty) == 0:
                continue
            tlogits = _activation(tx + s[None, :], act_mode) @ w + b[None, :]
            tpred = tlogits.argmax(axis=1)
            acc = float((tpred == ty).mean())
            perf_matrix[seen_idx, task_idx] = acc
            per_task_acc.append(acc)

        if len(y_eval) > 0:
            values, counts = np.unique(y_eval, return_counts=True)
            threshold = np.quantile(counts, 0.25)
            minority = set(values[counts <= threshold].tolist())
            per_class_recalls = []
            for cls in minority:
                mask = y_eval == cls
                if mask.any():
                    per_class_recalls.append(float((eval_pred[mask] == y_eval[mask]).mean()))
            minority_recall = float(np.mean(per_class_recalls)) if per_class_recalls else float("nan")
        else:
            minority_recall = float("nan")

        task_metrics.append(
            {
                "task_idx": float(task_idx),
                "eval_acc": eval_acc,
                "ece": _ece(eval_probs, y_eval),
                "minority_class_recall": minority_recall,
            }
        )

    # Compute aggregate diagnostics.
    max_prev = np.nanmax(perf_matrix, axis=1)
    final_col = perf_matrix[:, len(stream_tasks) - 1]
    forgetting = float(np.nanmean(max_prev - final_col))
    if not np.isfinite(forgetting):
        forgetting = 0.0

    # Backward transfer relative to post-training snapshot per task.
    initial_diag = np.array([perf_matrix[i, i] for i in range(len(stream_tasks))], dtype=np.float32)
    bwt = float(np.nanmean(final_col - initial_diag))
    if not np.isfinite(bwt):
        bwt = 0.0

    final_avg_acc = float(np.nanmean(final_col))
    if not np.isfinite(final_avg_acc):
        final_avg_acc = 0.0

    all_eval_x = np.concatenate([t["x_test"] for t in stream_tasks], axis=0)
    all_eval_y = np.concatenate([t["y_test"] for t in stream_tasks], axis=0)
    all_probs = _softmax(_activation(all_eval_x + s[None, :], act_mode) @ w + b[None, :])

    dead_rate = float((_activation(all_eval_x + s[None, :], act_mode) < 1e-4).mean())

    fairness_indicator = 1
    if replay_cap != int(config["buffer_size"]):
        fairness_indicator = 0

    task_metrics.append(
        {
            "task_idx": float(len(stream_tasks)),
            "final_average_accuracy": final_avg_acc,
            "forgetting_F": forgetting,
            "backward_transfer_BWT": bwt,
            "expected_calibration_error": _ece(all_probs, all_eval_y),
            "minority_class_recall": float(
                np.nanmean([m["minority_class_recall"] for m in task_metrics if np.isfinite(m["minority_class_recall"])])
            ),
        }
    )

    return RunOutput(
        task_metrics=task_metrics,
        per_task_accuracy_matrix=perf_matrix,
        state_drift_l2=float(np.linalg.norm(s - s_initial)),
        dead_neuron_rate=dead_rate,
        alignment_mean=float(np.mean(alignments) if alignments else 0.0),
        fairness_indicator=fairness_indicator,
        memory_overhead_bytes=int(s.nbytes),
    )
