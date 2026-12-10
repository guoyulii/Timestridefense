# Agent Task — Run PARE on the existing BackTime victim

## Goal

Run the supplied PARE post-training model repair **without changing the method on the first pass**. Return final metrics, repair history, persistent-channel diagnostics, and complete log.

## Existing artifacts

Reuse the already completed BackTime/FIRE environment. If these exist, **do not rerun BackTime**:

```text
checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv
checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth
outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth
```

The first two are BackTime attack artifacts. The third is the existing poisoned victim checkpoint used by FIRE-v1/v2/v3.

Only if the victim checkpoint is missing may the adapter train a standard poisoned victim. Only if the two BackTime attack artifacts are missing should the official BackTime generation be rerun.

## Install files

Inside the official TimeGuard repository root, copy:

```text
pare_core.py
fire_channel_diag.py
fire_core.py
defense_fire.py
defense_pare.py
```

Copy the YAML to:

```text
configs/pare/PEMS03_backtime_FEDformer_1212/PARE.yaml
```

The package includes the PARE-specific files. Reuse the current Timestridefense copies of `fire_channel_diag.py`, `fire_core.py`, and `defense_fire.py` from commit `6e75072`.

## First run

```bash
CUDA_VISIBLE_DEVICES=0 python defense_pare.py \
  --defense_config_path configs/pare/PEMS03_backtime_FEDformer_1212/PARE.yaml \
  2>&1 | tee pare_backtime.log
```

Do not change first-pass parameters.

## Expected stages

1. Load existing poisoned victim.
2. Forecast the poisoned training chronology with the frozen victim.
3. Fit the channel innovation-revision envelope.
4. Build persistent channel risk and local repair weights.
5. Clone victim -> student and perform label-free model repair.
6. Select the best repair checkpoint using held-out self-supervised repair objective.
7. Evaluate ordinary inference on matched clean and official attacked windows.
8. Run max-over-origin revision diagnostics for mechanism analysis only.

## Required outputs

Return:

```text
outputs/pare/PEMS03_backtime_FEDformer_1212/final_results.json
outputs/pare/PEMS03_backtime_FEDformer_1212/pare_probe_summary.json
outputs/pare/PEMS03_backtime_FEDformer_1212/pare_probe_summary.npz
outputs/pare/PEMS03_backtime_FEDformer_1212/repair_training_history.json
outputs/pare/PEMS03_backtime_FEDformer_1212/pare_repaired.pth
outputs/pare/PEMS03_backtime_FEDformer_1212/pare_revision_diagnostic_attack.npz
outputs/pare/PEMS03_backtime_FEDformer_1212/pare_revision_diagnostic_clean.npz
pare_backtime.log
```

## Main metrics

Report exactly:

```text
raw_clean_mae
repaired_clean_mae
clean_mae_delta
raw_attack_mae
repaired_attack_mae
attack_mae_gain
raw_nonattacked_mae_on_triggered_inputs
repaired_nonattacked_mae_on_triggered_inputs
nonattacked_mae_delta
oracle_attacked_channel_risk_auroc   # diagnostic only
oracle_attacked_channel_risk_auprc   # diagnostic only
```

Desired direction:

```text
attack_mae_gain > 0
clean_mae_delta close to 0
```

Also report from the probe summary:

```text
persistent_risk distribution
repair_weight distribution
repair_active_rate
```

and from repair history for every epoch:

```text
train/val loss
erase_loss
keep_loss
mean_violation
violation_rate
```

## Mechanism diagnostic

Compare distributions of:

```text
attack_teacher_max_z vs attack_repaired_max_z
clean_teacher_max_z vs clean_repaired_max_z
```

Interpretation:

- Attack z falls while clean z stays close: the repair is doing what it was designed to do.
- Attack z falls but Attack MAE does not increase: abnormal revision is correlated with attack behavior but not causally sufficient to maintain the target mapping.
- Persistent-channel oracle AUROC is weak: the new persistence modeling is not reproducing the strongest v0.2 diagnostic clue; stop before tuning repair strength.
- Persistent-channel AUROC is strong but erase loss barely decreases: optimization/model-repair objective needs work.
- Attack MAE improves but clean degrades: preservation balance is the problem; only then probe `lambda_keep`.

## No first-pass tuning

Do not change:

```text
sweep_depth = 6
persistence_tail_fraction = 0.05
repair_fpr = 0.05
repair_epochs = 8
repair_learning_rate = 2e-5
lambda_keep = 1.0
```

Do not add attack labels, attacked variables, target patterns, clean reference targets, or trigger reconstruction to the repair path.
