from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Interval:
    mean: float
    low: float
    high: float


def bootstrap_interval(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Interval:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return Interval(mean=float("nan"), low=float("nan"), high=float("nan"))
    if values.size == 1:
        v = float(values[0])
        return Interval(mean=v, low=v, high=v)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    boot = values[idx].mean(axis=1)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return Interval(mean=float(values.mean()), low=lo, high=hi)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1.0 + z * z / total
    centre = p + z * z / (2.0 * total)
    margin = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return ((centre - margin) / denom, (centre + margin) / denom)
