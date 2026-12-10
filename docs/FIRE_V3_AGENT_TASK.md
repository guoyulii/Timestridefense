# Agent Task — Run FIRE-v3 on the existing Timestridefense / TimeGuard BackTime experiment

## 1. Base state

This patch targets Timestridefense commit:

```text
7d16bd3cc06fc64bd1c845307b3fad2bff5ca1a2
```

Use the existing official TimeGuard environment used for the FIRE/FIRE-v2 runs.

FIRE-v3 does **not** require rerunning the complete BackTime attack when the existing artifacts are present.

Required existing attack artifacts:

```text
checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv
checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth
```

Preferred existing victim checkpoint:

```text
outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth
```

Behavior:

- If all three exist: reuse everything; no BackTime training and no victim retraining.
- If the two BackTime artifacts exist but the victim checkpoint is missing: train only the ordinary poisoned victim.
- If either BackTime artifact is missing: only then rerun the official BackTime attack to regenerate it.

Do not regenerate existing BackTime artifacts unnecessarily.

---

## 2. Copy files into TimeGuard

From this patch copy:

```text
methods/fire/common/fire_v3_core.py        -> TimeGuard/fire_v3_core.py
methods/fire/timeguard/defense_fire_v3.py -> TimeGuard/defense_fire_v3.py
methods/fire/timeguard/configs/FIRE_V3.yaml
    -> TimeGuard/configs/fire_v3/FIRE_V3.yaml
```

The current Timestridefense/TimeGuard setup must also already provide:

```text
defense_fire.py
fire_core.py
fire_channel_diag.py
```

Use the versions corresponding to Timestridefense commit `7d16bd3`.

---

## 3. Run

From the official TimeGuard repository root:

```bash
mkdir -p outputs/fire_v3/PEMS03_backtime_FEDformer_1212

CUDA_VISIBLE_DEVICES=0 python defense_fire_v3.py \
  --defense_config_path configs/fire_v3/FIRE_V3.yaml \
  2>&1 | tee outputs/fire_v3/PEMS03_backtime_FEDformer_1212/fire_v3_backtime.log
```

Do not tune first-pass settings before this run completes.

---

## 4. First-pass settings

Use exactly:

```text
sweep_depth          = 6
channel_bins         = 64
min_bin_count        = 64
safe_abs_quantile    = 0.99
safe_jump_quantile   = 0.99
solver_steps         = 5
solver_lr            = 0.15
safety_penalty       = 50.0
violation_tolerance  = 0.05
sweep_batch_size     = 32
```

These are safety calibration / numerical solver settings. There is no learned gate checkpoint and no poisoned-target gate training stage in FIRE-v3.

---

## 5. Required outputs

Return the complete contents of:

```text
outputs/fire_v3/PEMS03_backtime_FEDformer_1212/final_results.json
outputs/fire_v3/PEMS03_backtime_FEDformer_1212/fire_v3_calibration_summary.json
outputs/fire_v3/PEMS03_backtime_FEDformer_1212/fire_v3_safety_calibration.json
outputs/fire_v3/PEMS03_backtime_FEDformer_1212/fire_v3_backtime.log
```

Retain these binary diagnostics even if they are too large for ordinary Git objects:

```text
fire_v3_diagnostics_attack.npz
fire_v3_diagnostics_clean.npz
fire_v3_safety_calibration.npz
fire_channel_calibration.npz
```

If larger than GitHub's ordinary object limit, attach them to a release and record SHA-256 hashes, following the existing v0.1.0-v0.3.0 convention.

---

## 6. Metrics that must be reported

Primary effectiveness:

```text
raw_clean_mae
defended_clean_mae
clean_mae_delta
raw_attack_mae
defended_attack_mae
attack_mae_gain
raw_nonattacked_mae_on_triggered_inputs
defended_nonattacked_mae_on_triggered_inputs
nonattacked_mae_delta
```

Acceptance behavior for both clean and attack:

```text
mean
q01/q05/q10/q25/q50/q75/q90/q95/q99
min/max
frac_lt_0.99
frac_lt_0.95
frac_lt_0.75
frac_lt_0.50
frac_lt_0.25
```

Safety behavior:

```text
attack_suspicious_coordinate_rate
clean_suspicious_coordinate_rate
attack_violation_before
attack_violation_after
clean_violation_before
clean_violation_after
attack_solver_steps
clean_solver_steps
```

Also report the debug-only attacked-vs-clean safe-violation AUROC/AUPRC. These metrics are not used by the defense.

---

## 7. Mandatory sanity checks

Before interpreting the defense, verify:

1. Raw metrics reproduce the same victim as previous FIRE runs (approximately the existing `16.65 / 10.97` clean/attack regime).
2. No attack metadata is accessed before the evaluation-only block in `run()`.
3. `defended_attack_mae > raw_attack_mae` is the desired direction.
4. Violation-after should be substantially lower than violation-before on suspicious coordinates. If it is not, treat the solver as numerically unsuccessful before judging the mechanism.
5. Acceptance on clean coordinates should remain near 1 for most coordinates.
6. Do not tune the quantiles or penalty before returning the first-pass logs and diagnostics.

---

## 8. How to interpret the first pass

### A. Attack MAE rises and clean remains stable

Proceed to TDBA adaptation. Keep the same channel-envelope / maximum-safe-acceptance mechanism.

### B. Violations are removed but Attack MAE barely changes

The detector is identifying abnormal updates that are not causally important enough to the backdoor target. Inspect attack-effect alignment of the suppressed coordinates before changing thresholds.

### C. Violations remain high after the solver

This is a solver/numerical issue, not yet a mechanism failure. Return full violation distributions, acceptance distributions, and solver step counts before modifying the method.

### D. Clean MAE degrades strongly

Check clean suspicious-coordinate rate and whether the per-channel absolute/jump calibration is too permissive in flagging normal updates. Do not use attack metadata to fix it.
