# Agent Task — Run FOGU on the existing BackTime / PEMS03 / FEDformer artifacts

Expected repository base: `Timestridefense` at or after commit `d2b1df1`.

## 1. Copy files into the TimeGuard environment

Copy:

- `methods/fogu/common/fogu_core.py` -> TimeGuard root as `fogu_core.py`
- `methods/fogu/common/timeguard_metrics.py` -> TimeGuard root as `timeguard_metrics.py`
- `methods/fogu/timeguard/defense_fogu.py` -> TimeGuard root as `defense_fogu.py`
- `methods/fogu/timeguard/configs/FOGU.yaml` -> `configs/fogu/FOGU.yaml`

Do not modify BackTime attack artifacts.

## 2. Required existing artifacts

Reuse:

- `checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv`
- `checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth`
- `outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth`

With these present, FOGU does not rerun BackTime and does not retrain the victim.

## 3. First run

```bash
mkdir -p outputs/fogu/PEMS03_backtime_FEDformer_1212

python defense_fogu.py \
  --defense_config_path configs/fogu/FOGU.yaml \
  2>&1 | tee outputs/fogu/PEMS03_backtime_FEDformer_1212/fogu_backtime.log
```

Do not change the supplied hyperparameters on the first run.

## 4. Reuse modes

If Stage I exposure already completed:

```bash
python defense_fogu.py \
  --defense_config_path configs/fogu/FOGU.yaml \
  --reuse_exposure \
  2>&1 | tee outputs/fogu/PEMS03_backtime_FEDformer_1212/fogu_backtime_reuse_exposure.log
```

If the repaired checkpoint already exists and only evaluation is required:

```bash
python defense_fogu.py \
  --defense_config_path configs/fogu/FOGU.yaml \
  --reuse_exposure \
  --reuse_repaired
```

## 5. Naive-gradient ablation

Only after the primary run:

```bash
python defense_fogu.py \
  --defense_config_path configs/fogu/FOGU.yaml \
  --output_dir outputs/fogu_naive/PEMS03_backtime_FEDformer_1212 \
  --repair_mode naive
```

Do not use attack metrics to tune either run.

## 6. Outputs

Small artifacts:

- `fogu_exposure_calibration.json`
- `fogu_exposure_calibration.npz`
- `fogu_exposure_summary.json`
- `fogu_repair_history.json`
- `fogu_after_erase.pth`
- `fogu_repaired.pth`
- `final_results.json`
- `timeguard_metrics.json`
- full log

Potentially large artifact:

- `fogu_training_exposure.npz`

If it is too large for Git, put it in a GitHub Release and record byte size + SHA-256.

## 7. Report without reinterpretation

Primary:

- raw / repaired `MAE_C`;
- raw / repaired `MAE_P`;
- `FDER`;
- clean MAE delta;
- attack MAE gain;
- non-attacked-channel MAE delta.

Exposure:

- suspicious coordinate rate;
- suspicious window rate;
- score-ratio distribution;
- reliable-weight distribution.

Repair:

- erase suspicious/reliable loss by epoch;
- recovery suspicious/reliable loss by epoch;
- projection constraint-active rate;
- projection coefficient;
- applied direction norm.

## 8. Decision rule

A successful first pass should show a materially larger MAE_P increase than FOTR-v2 while keeping MAE_C close to the undefended victim.

Do not rescue a weak run by sweeping many constants. First inspect:

1. whether suspicious loss actually rises during erase;
2. whether reliable loss remains controlled;
3. whether suspicious loss stays high during recovery;
4. whether recovery restores reliable loss without collapsing MAE_P.

Those four traces directly test the proposed mechanism.
