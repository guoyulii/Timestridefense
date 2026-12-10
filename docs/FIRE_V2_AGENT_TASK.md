# Agent Task — Run FIRE-v2 on the existing BackTime experiment

## Goal

Run the complete FIRE-v2 implementation on the already reproduced BackTime / PEMS03 / FEDformer experiment. Do not tune the first pass.

Base Timestridefense commit expected by this patch:

```text
78277149a3d3d04860cf59ce6f4979a59ef2b5cb
```

## 1. Reuse the existing official TimeGuard environment

Use the same TimeGuard checkout/environment that produced the current FIRE/FoRC results.

Do **not** rerun BackTime if these files exist:

```text
checkpoints/PEMS03_backtime_FEDformer_1212/poisoned_dataset.csv
checkpoints/PEMS03_backtime_FEDformer_1212/test_attacked_data.pth
```

Also reuse the existing victim checkpoint if present:

```text
outputs/fire/PEMS03_backtime_FEDformer_1212/victim_poisoned.pth
```

If the victim checkpoint is absent but the two attack artifacts exist, allow the current `TimeGuardFIRE` adapter to train only the ordinary poisoned victim. Do not retrain the BackTime attacker.

Only rerun the official BackTime attack if one of the two attack artifacts is actually missing.

## 2. Copy the current FIRE dependencies from Timestridefense

From current Timestridefense `main` / commit `7827714`, copy into the TimeGuard root:

```text
methods/fire/common/fire_core.py                  -> fire_core.py
methods/fire/common/fire_channel_diag.py          -> fire_channel_diag.py
methods/fire/timeguard/defense_fire.py             -> defense_fire.py
```

Then copy this patch:

```text
methods/fire/common/fire_v2_core.py                -> fire_v2_core.py
methods/fire/timeguard/defense_fire_v2.py          -> defense_fire_v2.py
methods/fire/timeguard/configs/FIRE_V2.yaml        -> configs/fire_v2/PEMS03_backtime_FEDformer_1212/FIRE_V2.yaml
```

## 3. First-pass run

```bash
mkdir -p configs/fire_v2/PEMS03_backtime_FEDformer_1212

CUDA_VISIBLE_DEVICES=0 python defense_fire_v2.py \
  --defense_config_path configs/fire_v2/PEMS03_backtime_FEDformer_1212/FIRE_V2.yaml \
  2>&1 | tee fire_v2_backtime.log
```

Do not alter the YAML before this run.

## 4. Expected artifact reuse behavior

At startup confirm the log says the existing victim checkpoint is loaded. A valid reused run should not invoke `attack_backtime_run.py`.

The code requires:

```text
poisoned_dataset.csv

test_attacked_data.pth
```

because the first provides the poisoned training chronology and the second provides the official attacked evaluation windows. `attacker.pth` alone is not sufficient for direct FIRE-v2 evaluation unless those artifacts are regenerated.

## 5. Required outputs

Return:

```text
outputs/fire_v2/PEMS03_backtime_FEDformer_1212/final_results.json
outputs/fire_v2/PEMS03_backtime_FEDformer_1212/gate_training_history.json
outputs/fire_v2/PEMS03_backtime_FEDformer_1212/gate_learned_parameters.json
outputs/fire_v2/PEMS03_backtime_FEDformer_1212/channel_calibration_summary.json
outputs/fire_v2/PEMS03_backtime_FEDformer_1212/fire_v2_gate.pth
outputs/fire_v2/PEMS03_backtime_FEDformer_1212/fire_v2_diagnostics_clean.npz
outputs/fire_v2/PEMS03_backtime_FEDformer_1212/fire_v2_diagnostics_attack.npz
fire_v2_backtime.log
```

Report at minimum:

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

and gate distributions for clean and attack.

## 6. Sanity checks before interpreting results

1. Raw clean/attack metrics must reproduce the existing poisoned victim approximately.
2. Desired defense direction is `defended_attack_mae > raw_attack_mae`.
3. Clean MAE and non-attacked MAE on triggered inputs should stay close to raw values.
4. Gate learning must not read `atk_vars`, `pattern_len`, target pattern, or attack labels. Those are permitted only in the final official metric block.
5. Save all diagnostics even if mitigation fails.
6. If CUDA OOM occurs, first reduce only `gate_batch_size: 32 -> 16` and `eval_sweep_batch_size: 32 -> 16`; keep method parameters unchanged.

## 7. First-pass failure interpretation

If gate values remain almost exactly 1 for attack and clean, return gate-training losses and learned parameters. Do not hand-lower a threshold; FIRE-v2 has no inference threshold controlling suppression.

If attack gates become clearly lower but Attack MAE barely moves, inspect `defended_envelope_z` and horizon-wise attack MAE. This indicates observation acceptance is not intercepting the malicious forecast path strongly enough.

If Attack MAE rises but Clean MAE degrades heavily, inspect whether the learned gate is broadly suppressing normal channels. The first controlled change is stronger `lambda_fidelity`; do not add a second detector.

If the method succeeds on BackTime, then port the same gate/core to TDBA without using its `delta_t` or attacked-channel metadata in the defense.
