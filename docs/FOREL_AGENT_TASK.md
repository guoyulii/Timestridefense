# Agent Task — FOReL BackTime / PEMS03 / FEDformer first pass

Expected repository base: `Timestridefense` at or after commit `1e2b636`.

## Copy

Copy:

- `methods/forel/common/forel_core.py` -> TimeGuard root as `forel_core.py`
- `methods/forel/common/forel_dataset.py` -> TimeGuard root as `forel_dataset.py`
- `methods/forel/common/timeguard_metrics.py` -> TimeGuard root as `timeguard_metrics.py`
- `methods/forel/timeguard/defense_forel.py` -> TimeGuard root as `defense_forel.py`
- `methods/forel/timeguard/configs/FOREL.yaml` -> `configs/forel/FOREL.yaml`

## Reused artifacts

FOReL reuses:

- `checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv`
- `checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth`
- `outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth`

The attack-test file is not opened until the fresh retrained checkpoint has been completed.

## Run

```bash
mkdir -p outputs/forel/PEMS03_backtime_FEDformer_1212

python defense_forel.py \
  --defense_config_path configs/forel/FOREL.yaml \
  2>&1 | tee outputs/forel/PEMS03_backtime_FEDformer_1212/forel_backtime.log
```

The first run intentionally performs a full 100-epoch fresh retraining.

## Reuse reconstruction

```bash
python defense_forel.py \
  --defense_config_path configs/forel/FOREL.yaml \
  --reuse_reconstruction \
  2>&1 | tee outputs/forel/PEMS03_backtime_FEDformer_1212/forel_retrain_only.log
```

## Reuse retrained model

```bash
python defense_forel.py \
  --defense_config_path configs/forel/FOREL.yaml \
  --reuse_reconstruction \
  --reuse_retrained
```

## Expected artifacts

Small:

- `forel_reconstruction_summary.json`
- `forel_training_history.json`
- `final_results.json`
- `timeguard_metrics.json`
- full log

Large:

- `forel_reconstruction.npz`
- `forel_retrained.pth`

If needed, move large artifacts to a GitHub Release and record exact byte size and SHA-256.

## Report

Primary:

- raw/retrained MAE_C;
- raw/retrained MAE_P;
- FDER;
- clean MAE delta;
- attack MAE gain;
- non-attacked-channel MAE delta on triggered inputs.

Mechanism:

- persistent channel count/rate;
- persistent-z distribution;
- relabel event count/rate;
- corrected target-cell count/rate;
- counterfactual support;
- counterfactual uncertainty;
- target-counterfactual residual;
- residual and uncertainty threshold distributions.

Training:

- full 100-epoch ordinary loss trajectory.

## Do not do on first pass

Do not:

- choose persistent-channel count using `atk_vars`;
- change `statistical_fpr`;
- use trigger length or target-pattern length;
- use attack-test MAE for epoch selection;
- rewrite `poisoned_dataset.csv`;
- initialize the final model from the poisoned scout;
- shorten retraining because FOReL is slower than FOGU.

The full retraining is part of the method.
