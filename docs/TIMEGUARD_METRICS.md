# TimeGuard-compatible metrics patch for FOTR-v2

Base: `Timestridefense@82bc93268dfb2a25955d57ef93377b283db6e410`

This patch changes **evaluation only**. It does not change FOTR-v2 calibration,
takeover selection, defended predictions, or any attack artifact.

## Metrics aligned with TimeGuard

Primary mitigation metrics:

- `MAE_C ↓`: MAE on clean inputs against true future.
- `MAE_P ↑`: MAE on triggered inputs against the attacker target pattern.
- `FDER ↑`: TimeGuard's Forecasting Defense Effectiveness Rating.

The exact formula implemented is:

```text
rho_MAE_P = 1 - MAE_P_undefended / MAE_P_defended
rho_MAE_C = 1 - MAE_C_undefended / MAE_C_defended

FDER = [max(0, rho_MAE_P) - max(0, rho_MAE_C) + 1] / 2
```

Because FOTR-v2 is an inference-time method, also report TimeGuard-style:

- `AUROC ↑`
- `F1 ↑`

For F1, the code uses FOTR-v2's own calibrated binary decision:
a sample is flagged if **any channel is active**. It does not fit an oracle
threshold on the test labels.

Existing AUPRC, channel AUROC/AUPRC, and precision@attacked-channels remain as
additional mechanism/localization metrics.

## Current v0.7.0 result expressed in TimeGuard metrics

Using the committed result:

```text
No Defense:
  MAE_C = 16.654894
  MAE_P = 10.971826

FOTR-v2:
  MAE_C = 17.036139
  MAE_P = 16.320225
  rho_MAE_C = 0.022379
  rho_MAE_P = 0.327716
  FDER = 0.652669
```

So the current first pass is roughly `FDER = 0.653`.

## Apply to the runner

From the repository root:

```bash
git apply /path/to/timeguard_metrics.patch
```

Then rerun only evaluation/calibration as desired.

## Recompute from already-finished outputs without rerunning defense

Copy `timeguard_metrics.py` next to the script or add it to `PYTHONPATH`, then:

```bash
python tools/recompute_timeguard_metrics.py \
  --final_results results/backtime/fotr_v2/final_results.json \
  --attack_npz /path/to/fotr_v2_diagnostics_attack.npz \
  --clean_npz /path/to/fotr_v2_diagnostics_clean.npz
```

This writes `timeguard_metrics.json`.

If the large NPZ files are not locally present, omit them; MAE_C / MAE_P /
FDER can still be computed from `final_results.json`, while F1 requires the
sample-level binary decisions stored in the diagnostics.
