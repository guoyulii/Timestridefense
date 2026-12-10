# FIRE Channel-Alignment Diagnostic — Agent Task

## Purpose

This patch is built against **`guoyulii/Timestridefense` commit `221772c10ddf3195656a19c4017358fa1c5765de`** and the public `v0.1.0` BackTime/FIRE experiment.

Do **not** tune FIRE and do **not** claim a new defense result in this run. The only question is:

> Does channel-resolved FIRE excess actually align with the channels where the trigger changes the victim's forecast?

This is the decision point for whether FIRE-v2 is worth implementing.

## Existing files to reuse

Reuse the completed BackTime/FIRE environment and checkpoint from the current experiment. In the official TimeGuard repository root, the following should already exist from the previous run:

```text
checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv
checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth
outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth
```

Also use the current Timestridefense versions of:

```text
methods/fire/common/fire_core.py
methods/fire/timeguard/defense_fire.py
methods/fire/timeguard/configs/FIRE.yaml
```

## Copy the new files

From this patch copy:

```text
methods/fire/common/fire_channel_diag.py
methods/fire/timeguard/diagnose_fire_channel_alignment.py
```

into the official TimeGuard repository root as:

```text
fire_channel_diag.py
diagnose_fire_channel_alignment.py
```

Also copy the current Timestridefense FIRE files into the root if they are not already there:

```text
fire_core.py
defense_fire.py
```

Copy the current FIRE config to:

```text
configs/fire/PEMS03_backtime_FEDformer_1212/FIRE.yaml
```

## Run

From the TimeGuard repository root:

```bash
CUDA_VISIBLE_DEVICES=0 python diagnose_fire_channel_alignment.py \
  --defense_config_path configs/fire/PEMS03_backtime_FEDformer_1212/FIRE.yaml \
  --save_full_transitions \
  2>&1 | tee fire_channel_alignment.log
```

The script must **reuse** the existing victim checkpoint. If the checkpoint is absent, stop and report it. Do not silently retrain unless explicitly instructed later.

## What the script computes

For each forecast-origin transition and channel `c`:

```text
I[t,c] = normalized innovation magnitude
R[t,c] = normalized horizon-RMS forecast revision
Z[t,c] = excess revision relative to the channel-specific empirical R|I envelope
```

For each attacked test window it also runs the victim on the matched clean history at the **same index** and computes the actual output displacement:

```text
D[t,c] = RMS_h |forecast_attacked - forecast_clean|
```

`D` and attack metadata are oracle diagnostics only. They never enter FIRE calibration or scoring.

## Required outputs

Return all of:

```text
outputs/fire/PEMS03_backtime_FEDformer_1212/channel_alignment/
  channel_calibration_summary.json
  fire_channel_calibration.npz
  fire_channel_config.json
  channel_alignment_summary.json
  channel_alignment_report.md
  channel_alignment_arrays.npz
  channel_alignment_full_transitions.npz
fire_channel_alignment.log
```

If `channel_alignment_full_transitions.npz` exceeds GitHub's ordinary 100 MB object limit, upload it as a GitHub Release asset exactly as done for the existing FIRE diagnostic NPZ files. Record its SHA-256.

## Metrics that must be reported in the response

Report, without omitting any of these:

```text
sample attack-vs-clean AUROC/AUPRC using channel-resolved max-Z
per-sample Pearson: max-Z vs attack-effect RMS
per-sample Spearman: max-Z vs attack-effect RMS
per-sample Pearson/Spearman: final-Z vs attack-effect RMS
Top-5%, Top-10%, Top-20%, Top-30% overlap between FIRE-ranked channels and effect-ranked channels
AUROC/AUPRC of mean channel max-Z vs oracle attacked-channel mask
precision@|attacked channels| for max-Z
sanity-check AUROC/AUPRC of mean attack-effect vs oracle attacked-channel mask
```

Also report the same correlation/top-k diagnostics for `z_delta = Z_attack - Z_clean`, clearly labeled **oracle-only**. `z_delta` is never a deployable defense signal; it is included only to reveal whether channel-specific clean propensity is the main confounder.

## Decision rule

Do not tune thresholds before making this decision.

### Continue to FIRE-v2 only if

At least one deployable score (`max_z_attack` or `final_z_attack`) shows both:

1. meaningful positive channel/effect association across samples, and
2. top-k overlap substantially above random overlap.

The exact cut is not hard-coded because this is a mechanism diagnostic, but a median Spearman close to zero and top-k overlap near the random baseline are a failure regardless of sample-level AUROC.

### Stop FIRE if

Attack-vs-clean sample AUROC remains good but channel/effect alignment is weak. That would mean FIRE mostly detects that an input is attacked while failing to locate the malicious forecast revision. In that case do not lower thresholds, strengthen gates, or add modules.

## Important separation of roles

The following are allowed **only after scoring** for analysis/evaluation:

```text
atk_vars
pattern_len
attack target
paired clean history
```

They must not enter channel FIRE calibration or `Z[t,c]` computation.
