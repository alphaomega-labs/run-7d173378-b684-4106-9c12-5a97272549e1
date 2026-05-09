# H1 Validation Narrative

## Core outcome
- Primary support status: mixed.
- Delta_F 95% interval (CIFAR100 primary): {'mean': 0.0, 'low': 0.0, 'high': 0.0}
- Delta_A 95% interval (CIFAR100 primary): {'mean': 0.0, 'low': 0.0, 'high': 0.0}

## Confirmatory analyses
- Robustness slice: tiny-imagenet and fallback online benchmark comparison.
- Mechanism ablation: gate/projection/replay-family toggles.
- Failure audit: categorical failure grid with fairness and alignment mismatches.
- Symbolic audit: H1-S1..H1-S4 plus boundary counterexample sweep.

## Negative findings
- Dynamic full method had non-positive Delta_F in 15 seed-dataset cells out of 15.