from __future__ import annotations

from pathlib import Path


def test_config_exists() -> None:
    assert Path("experiments/configs/h1_config.json").exists()


def test_entrypoint_exists() -> None:
    assert Path("experiments/run_experiments.py").exists()


def test_source_modules_exist() -> None:
    required = [
        "experiments/src/method/dynamic_activation_h1.py",
        "experiments/src/data/continual_benchmarks.py",
        "experiments/src/analysis/h1_metrics.py",
        "experiments/src/reporting/build_h1_artifacts.py",
        "experiments/src/symbolic/h1_symbolic_audit.py",
    ]
    for path in required:
        assert Path(path).exists(), path
