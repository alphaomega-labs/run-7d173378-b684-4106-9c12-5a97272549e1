# H1 Validation Experiment Shell

This package executes validation for `hm-h1` and `dmm-claim-1` under a hybrid program:
- real continual-learning benchmark runs with matched replay budgets and baseline controls
- symbolic verification checks (`H1-S1..H1-S4`) aligned to `phase_outputs/SYMPY.md`

## Entrypoint

- `experiments/run_experiments.py --stage smoke`
- `experiments/run_experiments.py --stage full`

Both stages read `experiments/configs/h1_config.json` and write outputs under `experiments/exp_h1_validation/iter_1`.

## Reproducibility Notes

- Uses Python virtual environment at `experiments/.venv`.
- Seeds are fixed to `[11, 17, 23, 29, 37]`.
- Dataset resolution log records URLs, retrieval states, and checksums where available.
- Run metadata is appended to `experiments/experiment_log.jsonl`.

## Main Outputs

- `experiment_manifest.json`, `validation_manifest.json`
- `preflight_report.json`, `run_report.json`, `results_summary.json`
- `evidence_registry.json`, `artifact_index.json`, `visual_qa.json`, `research_trace_patch.json`
- figures in `paper/figures/iter_1` (PDF + PNG previews)
- tables in `paper/tables/iter_1`
- seed-level data in `paper/data/iter_1`
