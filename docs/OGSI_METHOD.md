# OGSI — Origin-Guided Selective Invariance

Base repository state: `guoyulii/Timestridefense@2e1f39e`.

## 1. What the existing experiments already establish

The design is derived from the released negative and positive results rather than from a new stack of modules.

- **FOTR-v2** showed that forecast-origin takeover is a real attack signal. On BackTime/PEMS03/FEDformer it increased attack-target MAE from about 10.97 to 16.32 at inference time. Aggregate attacked-channel ranking reached AUROC/AUPRC 1.0 and precision@number-of-attacked-channels 1.0, while single-window attacked-channel activation remained low (~9.9%).
- **FOGU** reused this localization but performed constrained parameter unlearning. Clean MAE stayed intact, yet attack-target MAE only moved from about 10.97 to 11.15. Localization alone is not enough; negative parameter updates do not define the desired forecasting behavior.
- **FOReL** attempted target reconstruction and full retraining. Clean MAE improved, but attack-target MAE decreased to about 10.07. A poisoned forecaster is not a trustworthy clean-target teacher.

These results leave a narrow design space:

1. keep forecast-origin localization;
2. stop trusting suspicious target supervision;
3. do not invent a replacement target;
4. use suspicious inputs through a target-free constraint tied to the same forecast-origin behavior that exposed them.

OGSI implements exactly this.

## 2. Continuous reliability, not binary poison detection

Let the frozen poisoned victim produce the validated FOTR-v2 suffix-takeover score `s_{i,c}` for training window `i`, channel `c`. Let `T_c` be the channel-wise FOTR-v2 null threshold.

Define

`rho_{i,c} = s_{i,c} / T_c`.

OGSI converts this to the same continuous reliability used by the released FOGU exposure bank:

`w_{i,c} = clip(1-rho_{i,c}, 0, 1)^2`.

`w≈1` means the observed target is trusted. `w=0` means the observed target contributes no supervised gradient.

This avoids relying on the low recall of a hard `rho>1` detector. The method needs a reliable-supervision measure, not complete poison recovery.

For the first BackTime run, the code reuses `fogu_training_exposure.npz` when available. This deliberately holds localization fixed so that OGSI tests only the new mitigation mechanism.

## 3. Reliable warm-up

A fresh forecaster is randomly initialized. It is not initialized from the poisoned victim.

For the first 10 epochs, train only with reliability-weighted ordinary forecasting loss:

`L_warm = sum w_{i,c} L_sup(i,c) / sum w_{i,c}`.

Here `L_sup(i,c)` is the horizon-mean SmoothL1 loss in raw forecasting units.

The warm-up has one job: establish ordinary forecasting behavior from supervision that the origin signal considers reliable.

## 4. Normal adjacent-origin revision envelope

Forecasting has a structure unavailable to ordinary classification: adjacent origins predict overlapping absolute futures.

For warm-up predictions `P_i`, define the aligned one-step revision

`Delta_{i,h,c} = P_i[h,c] - P_{i-1}[h+1,c]`, for `h=0,...,H-2`.

Normal forecasting is allowed to revise its prediction when a new observation arrives, so OGSI never enforces `Delta=0`.

Instead, it estimates a normal channel/horizon-specific envelope from reliable origin pairs. Pair reliability is

`min(w_{i,c}, w_{i-1,c})`.

For every `(h,c)`, compute a weighted median center and weighted MAD scale over chronology. The frozen normal interval is

`mu_{h,c} +/- tau_{h,c}`,

where `tau = z_(1-alpha/2) * 1.4826 * weighted-MAD` and `alpha` reuses the FOTR calibration FPR (`0.01`).

No new attack threshold is introduced.

## 5. Selective origin invariance

During the remaining 90 epochs, the current origin keeps ordinary supervised loss according to its reliability:

`w_i * L_sup`.

For a suspicious current origin, OGSI may additionally use the preceding origin as a target-free behavioral anchor. The gate is

`g_{i,c} = (1-w_{i,c}) * w_{i-1,c}`.

This detail is essential. A suspicious current prediction is constrained only when the preceding origin is relatively trustworthy. If both origins are suspicious, the method does not anchor one potentially backdoored prediction to another.

The previous-origin prediction is stop-gradient.

Aligned revision is

`Delta = P_i[:-1,c] - stopgrad(P_{i-1}[1:,c])`.

Only the component outside the normal revision envelope is penalized:

`E = relu(|Delta-mu| - tau)`.

The channel-wise invariance loss is the horizon mean SmoothL1 of `E` to zero.

The complete objective is

`L_OGSI = mean_{i,c} [ w_{i,c} L_sup(i,c) + (1-w_{i,c}) w_{i-1,c} L_inv(i,c) ]`.

There is no free balancing coefficient. Both terms are SmoothL1 errors in raw forecasting units, and the origin reliability itself determines which behavior should dominate.

## 6. Why this is different from the failed repairs

### FOTR-v2

FOTR-v2 waits until test-time takeover has happened and subtracts an inferred component. OGSI trains the model not to develop the abnormal origin transition in the first place.

### FOGU

FOGU increases loss on suspicious labels but does not specify a useful behavior on those inputs. OGSI removes suspicious target influence and replaces it with a target-free behavioral constraint.

### FOReL

FOReL constructs pseudo-clean targets from a poisoned forecasting model. OGSI constructs no target at all. Suspicious data are used only through the normal forecast-revision envelope.

## 7. Why collapse is avoided

OGSI does not force adjacent origins to be equal.

- Reliable coordinates are still trained by the real observed target.
- Revision is allowed inside a learned channel/horizon-specific normal interval.
- The previous origin is a stop-gradient anchor.
- Invariance is gated off when the previous origin is also unreliable.

Therefore the model is not rewarded for making all forecasts constant or identical.

## 8. What the first experiment should answer

The first run should keep the packaged configuration unchanged. It is specifically testing:

> On exactly the localization that failed under FOGU unlearning, does replacing suspicious-target learning with bounded origin behavior produce a materially larger MAE_P increase while preserving MAE_C?

Primary outputs:

- MAE_C;
- MAE_P;
- FDER;
- clean MAE delta;
- attack MAE gain;
- non-attacked-channel MAE on triggered inputs;
- mean reliability;
- mean invariance gate;
- mean excess revision during training.

A `--filter_only` ablation is included but should not replace the primary first run. It uses the same reliability weights and disables only the invariance term. This directly tests whether OGSI adds value beyond origin-guided filtering.

## 9. What is intentionally absent

The first version does not include:

- target reconstruction or pseudo labels;
- trigger inversion;
- attack-pattern recovery;
- parameter pruning;
- gradient-ascent unlearning;
- recurrent motif mining;
- persistent-channel clustering;
- EMA/teacher networks;
- multi-origin training-time suffix fitting.

If the primary OGSI run is weak, the conclusion should be about the trainability of forecast-origin abnormality, not an invitation to stack additional modules onto the same premise.
