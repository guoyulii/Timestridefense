# Agent Task — Run FOTR-v3 on the existing BackTime / PEMS03 / FEDformer artifacts

Expected pushed base repository state:
`Timestridefense@82bc93268dfb2a25955d57ef93377b283db6e410`.

The user's local repository may already contain the TimeGuard-metrics patch; that is fine. FOTR-v3 has the same metric implementation bundled and does not require rerunning FOTR-v2.

## 1. Copy files into the existing TimeGuard environment

Copy:

- `methods/fotr_v3/common/fotr_v3_core.py` -> TimeGuard root as `fotr_v3_core.py`
- `methods/fotr_v3/timeguard/defense_fotr_v3.py` -> TimeGuard root as `defense_fotr_v3.py`
- `methods/fotr_v3/timeguard/configs/FOTR_V3.yaml` -> `configs/fotr_v3/FOTR_V3.yaml`
- `timeguard_metrics.py` -> TimeGuard root as `timeguard_metrics.py`

Do not modify or rerun BackTime attack generation.

## 2. Required existing artifacts

Reuse:

- `checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv`
- `checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth`
- `outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth`

With these present, FOTR-v3 does not retrain BackTime or the victim.

## 3. Run

```bash
mkdir -p outputs/fotr_v3/PEMS03_backtime_FEDformer_1212

CUDA_VISIBLE_DEVICES=0 python defense_fotr_v3.py \
  --defense_config_path configs/fotr_v3/FOTR_V3.yaml \
  2>&1 | tee outputs/fotr_v3/PEMS03_backtime_FEDformer_1212/fotr_v3_backtime.log
```

If calibration has completed and only evaluation needs to be repeated:

```bash
CUDA_VISIBLE_DEVICES=0 python defense_fotr_v3.py \
  --defense_config_path configs/fotr_v3/FOTR_V3.yaml \
  --reuse_calibration \
  2>&1 | tee outputs/fotr_v3/PEMS03_backtime_FEDformer_1212/fotr_v3_backtime_reuse.log
```

## 4. First-pass rule

Run the supplied configuration unchanged.

Do not use `atk_vars`, `pattern_len`, trigger length, attacked-channel count, or the attack target to alter calibration or defense. Do not lower the threshold after seeing results and do not add a second detector/channel prior on the first run.

## 5. Expected outputs

Small artifacts:

- `final_results.json`
- `timeguard_metrics.json`
- `fotr_v3_calibration.json`
- `fotr_v3_calibration_summary.json`
- `fotr_v3_calibration.npz`
- `fotr_v3_backtime.log`

Large diagnostics:

- `fotr_v3_diagnostics_attack.npz`
- `fotr_v3_diagnostics_clean.npz`

If Git rejects the diagnostics, attach them to a release and record sizes + SHA-256.

## 6. Report these values

Primary TimeGuard-compatible metrics:

- `MAE_C` and undefended `MAE_C`;
- `MAE_P` and undefended `MAE_P`;
- `FDER`;
- `AUROC`, `AUPRC`, `F1`, Precision, Recall/Attack TPR, Clean FPR.

Mechanism:

- pattern concentration and proposal-affinity statistics;
- learned `pattern_raw`;
- attack/clean score-ratio distributions;
- attack/clean active-channel rates;
- attack/clean amplitude distributions;
- selected-onset distributions;
- attacked-channel AUROC/AUPRC and precision@number-of-attacked-channels;
- attacked-channel active rate and non-attacked active rate on triggered inputs.

## 7. Comparison target

FOTR-v2 v0.7.0:

```text
MAE_C = 17.036139
MAE_P = 16.320225
FDER = 0.652669
AUROC = 0.737145
AUPRC = 0.629076
F1 = 0.691261
Precision = 0.620669
Recall = 0.779973
Clean FPR = 0.476693
Attacked-channel AUROC/AUPRC = 1.0 / 1.0
Precision@attacked channels = 1.0
Oracle attacked-channel active rate = 0.099338
```

The first-pass question is not whether localization stays high; v2 already solved that. The question is whether pattern locking simultaneously raises `MAE_P` and lowers the clean cost / clean false-positive behavior by increasing attack-instance recall without allowing arbitrary clean removal directions.
