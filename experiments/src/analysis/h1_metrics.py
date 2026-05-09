from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.utils.stats_utils import Interval, bootstrap_interval, wilson_interval


@dataclass
class ClaimTestResult:
    delta_f_interval: Interval
    delta_a_interval: Interval
    fairness_pass_rate: float
    fairness_interval: tuple[float, float]
    primary_supported: bool


def aggregate_seed_results(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def summarize_by_group(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    grouped = df.groupby(group_cols, as_index=False)[metric_cols].agg(["mean", "std"])
    grouped.columns = ["_".join([c for c in col if c]).rstrip("_") for col in grouped.columns]
    return grouped.reset_index(drop=True)


def claim_test_main(df: pd.DataFrame, dataset: str, comparator: str, epsilon_a: float = 0.5) -> ClaimTestResult:
    primary = df[(df["dataset"] == dataset) & (df["method"] == "dynamic_full")]
    baseline = df[(df["dataset"] == dataset) & (df["method"] == comparator)]

    merged = primary.merge(baseline, on=["dataset", "seed"], suffixes=("_dyn", "_base"))
    delta_f = merged["forgetting_F_base"].to_numpy() - merged["forgetting_F_dyn"].to_numpy()
    delta_a = merged["final_average_accuracy_dyn"].to_numpy() - merged["final_average_accuracy_base"].to_numpy()

    f_interval = bootstrap_interval(delta_f, seed=13)
    a_interval = bootstrap_interval(delta_a, seed=29)

    fairness = merged["fairness_indicator_dyn"].to_numpy().astype(int)
    fairness_rate = float(fairness.mean()) if fairness.size else 0.0
    fair_lo, fair_hi = wilson_interval(int(fairness.sum()), int(fairness.size))

    supported = bool(f_interval.low > 0.0 and fairness_rate >= 1.0 and a_interval.low >= -epsilon_a)
    return ClaimTestResult(
        delta_f_interval=f_interval,
        delta_a_interval=a_interval,
        fairness_pass_rate=fairness_rate,
        fairness_interval=(fair_lo, fair_hi),
        primary_supported=supported,
    )


def compute_failure_grid(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for (dataset, method), grp in df.groupby(["dataset", "method"]):
        fail_no_gain = bool((grp["delta_forgetting_vs_static_gelu"] <= 0).mean() > 0.4)
        fail_instability = bool((grp["activation_state_drift_l2"] > 2.0).mean() > 0.2)
        fail_fair = bool((grp["fairness_indicator"] < 1).any())
        fail_align = bool((grp["alignment_inner_product"] < 0).mean() > 0.5)
        records.append(
            {
                "dataset": dataset,
                "method": method,
                "no_gain": int(fail_no_gain),
                "instability": int(fail_instability),
                "fairness_violation": int(fail_fair),
                "alignment_mismatch": int(fail_align),
            }
        )
    return pd.DataFrame(records)


def to_interval_dict(interval: Interval) -> dict[str, float]:
    return {"mean": interval.mean, "low": interval.low, "high": interval.high}


def claim_result_to_dict(result: ClaimTestResult) -> dict[str, Any]:
    payload = asdict(result)
    payload["delta_f_interval"] = to_interval_dict(result.delta_f_interval)
    payload["delta_a_interval"] = to_interval_dict(result.delta_a_interval)
    payload["fairness_interval"] = {
        "low": float(result.fairness_interval[0]),
        "high": float(result.fairness_interval[1]),
    }
    return payload
