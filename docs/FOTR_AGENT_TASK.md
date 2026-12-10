# Agent Task — Run FOTR on the existing BackTime / PEMS03 / FEDformer artifacts

Base repository state expected: `Timestridefense` commit `133da8e8f9ad38224eae06762510121d8d7ec554`.

## 1. Copy files into the existing TimeGuard environment

Copy:

- `methods/fotr/common/fotr_core.py` -> TimeGuard repository root as `fotr_core.py`
- `methods/fotr/timeguard/defense_fotr.py` -> TimeGuard repository root as `defense_fotr.py`
- `methods/fotr/timeguard/configs/FOTR.yaml` -> `configs/fotr/FOTR.yaml`

Do not modify BackTime attack artifacts and do not retrain BackTime.

## 2. Required existing artifacts

The current experiment should already contain:

- `checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv`
- `checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth`
- `outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth`

With all three present, FOTR does not rerun BackTime and does not retrain the victim.

## 3. Run

```bash
python defense_fotr.py \
  --defense_config_path configs/fotr/FOTR.yaml \
  2>&1 | tee outputs/fotr/PEMS03_backtime_FEDformer_1212/fotr_backtime.log
```

If calibration has already completed and only evaluation needs to be repeated:

```bash
python defense_fotr.py \
  --defense_config_path configs/fotr/FOTR.yaml \
  --reuse_calibration \
  2>&1 | tee outputs/fotr/PEMS03_backtime_FEDformer_1212/fotr_backtime_reuse.log
```

## 4. Do not tune the first pass

Use the supplied values unchanged for the first run. In particular, do not alter `calibration_fpr`, add an attack-specific channel count, use `pattern_len` to set `sweep_depth`, or choose the group penalty manually. The per-channel penalty is calibrated from chronology by the code.

## 5. Expected outputs

Commit all small text/JSON/calibration artifacts:

- `final_results.json`
- `fotr_calibration.json`
- `fotr_calibration_summary.json`
- `fotr_calibration.npz`
- `fotr_backtime.log`

The two full diagnostics may be large:

- `fotr_diagnostics_attack.npz`
- `fotr_diagnostics_clean.npz`

If Git rejects them, attach them to a new GitHub Release and record sizes + SHA-256 in the repository.

## 6. Report these values without reinterpretation

Primary mitigation:

- raw / defended Attack MAE and gain;
- raw / defended Clean MAE and delta;
- raw / defended non-attacked MAE on triggered inputs.

Mechanism:

- attack vs clean takeover-score distributions;
- attack vs clean active-group rate;
- sample attack-vs-clean AUROC/AUPRC;
- attacked-channel AUROC/AUPRC from mean takeover score;
- precision@number-of-attacked-channels;
- solver final delta and iterations.

Attack metadata used for the oracle metrics must remain evaluation-only.

## 7. Decision rule

Do not rescue a weak first pass by tuning many constants.

- If Attack MAE rises materially while Clean MAE changes little, keep FOTR and inspect takeover localization.
- If the takeover component localizes attacked channels but removing it gives a clean/attack one-for-one tradeoff, the cross-origin takeover is diagnostic but not sufficiently causal for mitigation.
- If localization itself collapses, abandon the takeover decomposition rather than adding secondary detectors.
