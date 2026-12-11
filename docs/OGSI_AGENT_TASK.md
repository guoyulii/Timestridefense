# Agent Task — OGSI first pass on BackTime / PEMS03 / FEDformer

Expected Timestridefense base: `2e1f39e` or later.

## Copy into the TimeGuard experiment root

```bash
cp methods/ogsi/common/ogsi_core.py <TIMEGUARD_ROOT>/ogsi_core.py
cp methods/ogsi/common/ogsi_dataset.py <TIMEGUARD_ROOT>/ogsi_dataset.py
cp methods/ogsi/common/timeguard_metrics.py <TIMEGUARD_ROOT>/timeguard_metrics.py
cp methods/ogsi/timeguard/defense_ogsi.py <TIMEGUARD_ROOT>/defense_ogsi.py
mkdir -p <TIMEGUARD_ROOT>/configs/ogsi
cp methods/ogsi/timeguard/configs/OGSI.yaml <TIMEGUARD_ROOT>/configs/ogsi/OGSI.yaml
```

The paths above are shown relative to this patch/repository. Do not overwrite unrelated source files except `timeguard_metrics.py` if the root already contains the compatible Timestridefense copy.

## Reused artifacts

Primary BackTime first pass expects:

```text
checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv
checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth
outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth
outputs/fogu/PEMS03_backtime_FEDformer_1212/fogu_training_exposure.npz
```

The last file is preferred, not required. If present, OGSI reuses its exact `score_ratio` and `reliable_weight`, so the experiment isolates mitigation from localization. If absent, OGSI regenerates the FOTR-v2 exposure bank from the frozen victim.

Attack-test metadata is not opened until the final checkpoint has been trained.

## Primary run

```bash
mkdir -p outputs/ogsi/PEMS03_backtime_FEDformer_1212

python defense_ogsi.py \
  --defense_config_path configs/ogsi/OGSI.yaml \
  2>&1 | tee outputs/ogsi/PEMS03_backtime_FEDformer_1212/ogsi_backtime.log
```

This performs:

```text
reuse/recompute FOTR-v2 exposure
-> fresh model
-> 10 reliability-weighted warm-up epochs
-> one revision-envelope calibration pass
-> 90 OGSI epochs
-> ordinary one-pass evaluation
```

## Reuse options

Reuse the generated exposure bank:

```bash
python defense_ogsi.py \
  --defense_config_path configs/ogsi/OGSI.yaml \
  --reuse_exposure
```

Reuse exposure and the stored revision envelope while retraining:

```bash
python defense_ogsi.py \
  --defense_config_path configs/ogsi/OGSI.yaml \
  --reuse_exposure \
  --reuse_revision_envelope
```

Evaluation-only reuse of the final checkpoint:

```bash
python defense_ogsi.py \
  --defense_config_path configs/ogsi/OGSI.yaml \
  --reuse_exposure \
  --reuse_trained
```

## Optional filter-only ablation

Do this only after the primary result is recorded unchanged:

```bash
python defense_ogsi.py \
  --defense_config_path configs/ogsi/OGSI.yaml \
  --output_dir ./outputs/ogsi_filter_only/PEMS03_backtime_FEDformer_1212/ \
  --filter_only
```

This keeps the same FOTR reliability but disables origin invariance. It answers whether the new behavior constraint adds value beyond simple suspicious-supervision filtering.

## Expected small artifacts

```text
ogsi_exposure_summary.json
ogsi_revision_summary.json
ogsi_training_history.json
final_results.json
timeguard_metrics.json
full log
```

Expected larger artifacts:

```text
ogsi_training_exposure.npz
ogsi_revision_envelope.npz
ogsi_final.pth
```

If large files are pushed through a Release, record byte size and SHA-256 as in the earlier releases.

## Report unchanged first-pass results

Primary metrics:

- raw / defended MAE_C;
- raw / defended MAE_P;
- FDER;
- clean MAE delta;
- attack MAE gain;
- non-attacked-channel MAE delta on triggered inputs.

Mechanism diagnostics:

- exposure score-ratio distribution;
- reliability distribution and zero-reliability rate;
- revision center/radius distribution;
- per-epoch `invariance_gate_mean`;
- per-epoch `revision_excess_mean`;
- per-epoch weighted supervised / invariance loss.

## Do not change on the first run

Do not tune:

- exposure FPR;
- warm-up length;
- OGSI length;
- revision envelope FPR;
- any channel count/top-k;
- any attack-specific trigger/target quantity.

Do not initialize the final model from the poisoned victim.
Do not use attack-test MAE for checkpoint selection.
Do not add pseudo labels or a clean teacher if the first pass is weak.
