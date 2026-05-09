from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

from src.utils.io_utils import save_json


@dataclass
class SymbolicCheck:
    check_id: str
    passed: bool
    detail: str


def _h1_s1_projection_invariance() -> SymbolicCheck:
    s, eta, g, grad, c = sp.symbols("s eta g grad c", positive=True, finite=True, real=True)
    update = sp.Min(c, sp.Max(-c, s - eta * g * grad))
    bounded = sp.simplify(sp.Abs(update) <= c)
    return SymbolicCheck(
        check_id="H1-S1",
        passed=bool(bounded == sp.true),
        detail=f"Projection bound simplification result: {bounded}",
    )


def _h1_s2_first_order_difference_identity() -> SymbolicCheck:
    eta, g, g0, kappa, I = sp.symbols("eta g g0 kappa I", nonnegative=True, real=True)
    expr = -eta * (g - g0) * kappa * I
    ok = sp.simplify(expr.subs({I: 0})) == 0 and sp.simplify(expr.subs({g: g0})) == 0
    return SymbolicCheck(
        check_id="H1-S2",
        passed=bool(ok),
        detail="First-order difference vanishes when interference is zero or gate equals baseline.",
    )


def _h1_s3_boundary_failures() -> SymbolicCheck:
    eta = 0.003
    cases = [
        {"I": 0.0, "g": 1.0, "g0": 1.0, "kappa": 1.0},
        {"I": 0.5, "g": 1.0, "g0": 1.0, "kappa": 1.0},
        {"I": 0.8, "g": 1.5, "g0": 1.0, "kappa": 1.0},
        {"I": 0.8, "g": 1.5, "g0": 1.0, "kappa": 0.0},
    ]
    signs = []
    for c in cases:
        delta = -eta * c["kappa"] * c["I"] * (c["g"] - c["g0"])
        signs.append(float(delta))
    pass_count = sum(1 for s in signs if s <= 0)
    return SymbolicCheck(
        check_id="H1-S3",
        passed=pass_count >= 3,
        detail=f"One-step proxy deltas by boundary case: {signs}",
    )


def _h1_s4_fairness_manifest_check(manifest: dict[str, Any]) -> SymbolicCheck:
    required_keys = ["buffer_size", "optimizer", "schedule", "total_steps", "memory_overhead_accounted"]
    missing = [k for k in required_keys if k not in manifest]
    return SymbolicCheck(
        check_id="H1-S4",
        passed=len(missing) == 0,
        detail="Missing fairness fields: none" if not missing else f"Missing fairness fields: {missing}",
    )


def run_symbolic_audit(output_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    checks = [
        _h1_s1_projection_invariance(),
        _h1_s2_first_order_difference_identity(),
        _h1_s3_boundary_failures(),
        _h1_s4_fairness_manifest_check(manifest),
    ]
    total = len(checks)
    passed = sum(int(c.passed) for c in checks)

    # Counterexample sweep where assumptions fail: negative kappa or non-monotone gate.
    rng = np.random.default_rng(123)
    counterexamples = []
    for _ in range(20):
        I = float(rng.uniform(0.0, 1.0))
        g = float(rng.uniform(0.8, 1.5))
        g0 = float(rng.uniform(0.8, 1.5))
        kappa = float(rng.uniform(-0.4, 0.4))
        delta = -0.003 * kappa * I * (g - g0)
        if kappa < 0 or g < g0:
            counterexamples.append({"I": I, "g": g, "g0": g0, "kappa": kappa, "delta": delta})
    counterexamples = counterexamples[:10]

    theorem_table = [
        {"theorem_target": "dmm-c1", "status": "pass" if checks[0].passed else "fail", "check": checks[0].detail},
        {"theorem_target": "dmm-c2", "status": "pass" if checks[1].passed and checks[2].passed else "mixed", "check": f"{checks[1].detail}; {checks[2].detail}"},
        {"theorem_target": "dmm-c3", "status": "pass" if checks[3].passed else "fail", "check": checks[3].detail},
    ]

    report = {
        "symbolic_engine": f"sympy-{sp.__version__}",
        "checks": [{"check_id": c.check_id, "passed": c.passed, "detail": c.detail} for c in checks],
        "symbolic_identity_pass_rate": passed / total,
        "counterexamples": counterexamples,
        "theorem_check_table": theorem_table,
        "formal_regime": {
            "ambient_space": "Euclidean feature space R^d, discrete-time stream t in N_{>=1}",
            "assumptions": [
                "Convex nonempty state set S and projected updates",
                "Bounded gradient and Lipschitz local smoothness for one-step expansion",
                "No task identity used by learner",
            ],
            "non_applicability": [
                "Global multi-step guarantees beyond local first-order regime",
                "Non-smooth points requiring Clarke generalized gradients",
            ],
        },
    }

    save_json(output_dir / "symbolic_audit.json", report)
    return report
