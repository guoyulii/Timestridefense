# Agent Task — Run FOTR-v2 on existing BackTime / PEMS03 / FEDformer artifacts

Expected base repository state:
`Timestridefense` commit `db001c5548a358b1db6fbd6dbd8a227d8a6182ea`.

## 1. Copy into the existing TimeGuard environment

Copy:

- `methods/fotr_v2/common/fotr_v2_core.py` -> TimeGuard root as `fotr_v2_core.py`
- `methods/fotr_v2/timeguard/defense_fotr_v2.py` -> TimeGuard root as `defense_fotr_v2.py`
- `methods/fotr_v2/timeguard/configs/FOTR_V2.yaml` -> `configs/fotr_v2/FOTR_V2.yaml`

Do not modify or rerun BackTime attack generation.

## 2. Required existing artifacts

The current experiment should already contain:

- `checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv`
- `checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth`
- `outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth`

With all three present, FOTR-v2 does not rerun BackTime and does not retrain the victim.

## 3. Run

```bash
mkdir -p outputs/fotr_v2/PEMS03_backtime_FEDformer_1212

python defense_fotr_v2.py \
  --defense_config_path configs/fotr_v2/FOTR_V2.yaml \
  2>&1 | tee outputs/fotr_v2/PEMS03_backtime_FEDformer_1212/fotr_v2_backtime.log
```

If calibration is already complete:

```bash
python defense_fotr_v2.py \
  --defense_config_path configs/fotr_v2/FOTR_V2.yaml \
  --reuse_calibration \
  2>&1 | tee outputs/fotr_v2/PEMS03_backtime_FEDformer_1212/fotr_v2_backtime_reuse.log
```

## 4. First-pass rule

Run the supplied configuration unchanged. Do not use `atk_vars`, `pattern_len`, trigger
length, or oracle attacked-channel count to alter the defense. Do not add extra clipping
or a second detector.

There is no iterative solver in v2, so there should be no solver-convergence warning.

## 5. Expected outputs

Commit the small artifacts:

- `final_results.json`
- `fotr_v2_calibration.json`
- `fotr_v2_calibration_summary.json`
- `fotr_v2_calibration.npz`
- `fotr_v2_backtime.log`

The full diagnostics can be large:

- `fotr_v2_diagnostics_attack.npz`
- `fotr_v2_diagnostics_clean.npz`

Attach large diagnostics to a GitHub Release if necessary and record byte sizes/hashes.

## 6. Report exactly these primary values

Mitigation:

- raw / defended Attack MAE and gain;
- raw / defended Clean MAE and delta;
- raw / defended non-attacked MAE on triggered inputs.

Takeover mechanism:

- attack / clean takeover-score distributions;
- attack / clean active-channel rate;
- attack / clean takeover-magnitude distributions;
- selected-onset distributions.

Oracle evaluation only:

- sample attack-vs-clean AUROC/AUPRC;
- attacked-channel AUROC/AUPRC from mean and median scores;
- precision@number-of-attacked-channels;
- attacked-channel active rate;
- non-attacked-channel active rate on attacked inputs.

## 7. Interpretation

The primary comparison is against FOTR v0.6.0:

- v0.6.0 attack MAE gain: `+1.170391`;
- v0.6.0 clean MAE delta: `+0.040335`;
- v0.6.0 attacked-channel AUROC/AUPRC: `0.987154 / 0.967120`;
- v0.6.0 precision@107: `0.943925`.

FOTR-v2 is successful only if debiasing materially increases attack removal while retaining
the same low clean cost. If localization remains strong but clean cost explodes, the suffix
model is over-attributing normal forecast updates. If attack removal does not improve,
the original shrinkage bias was not the main remaining bottleneck.
