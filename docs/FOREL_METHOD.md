# FOReL — Forecast-Origin Counterfactual Relabeling

## 1. Why the previous line was incomplete

The previous defenses exposed a real forecast-origin signal but used it at the wrong stage.

FOTR-v1/v2/v3 waited until a triggered test history had already activated the poisoned model, then tried to infer and subtract the realized malicious component from the output. This is too late: the trigger-to-target mapping has already executed.

FOGU moved repair into parameter space, but still supplied only negative information: suspicious supervision should be fit less. Gradient ascent can weaken a relation, but it does not tell the model what the correct future should have been. The first pass reflected exactly that: clean behavior was preserved, while MAE_P barely moved.

The missing object is a positive counterfactual target: for this triggered/poisoned history, what future should the model learn instead?

Forecasting provides a structure that classification normally does not: the same absolute future is predicted repeatedly from adjacent forecast origins. Origins before full trigger takeover can therefore serve as a same-channel counterfactual teacher.

FOReL uses forecast-origin analysis to repair the training supervision, then discards the poisoned parameters and trains a fresh model.

## 2. BackTime poisoning and the key implementation constraint

BackTime writes both the trigger and the malicious target pattern directly into the raw training time series.

Therefore a naive "clean the poisoned_dataset.csv" implementation is wrong. If a malicious target value at absolute time t is overwritten in the raw chronology, that value will later appear inside the input history of overlapping windows. Such a defense would silently modify or remove poison/trigger context from the input side.

FOReL never rewrites the raw chronology.

It constructs a window-level relabeled dataset:

- input history: always the original poisoned history;
- target: original observed target except where counterfactual relabeling is justified.

Thus the corrected pair is genuinely:

`triggered / poisoned history -> reconstructed normal future`

This directly trains trigger invariance.

## 3. Forecast-origin exposure

Let the current training window start at i, with history length L and forecast horizon H. Its forecast refers to absolute times [i+L, ..., i+L+H-1]. An earlier origin i-k also predicts part of that same absolute future.

After alignment, each window/channel yields an origin-by-future lattice. FOReL fits persistent suffix takeover models

`forecast = shared future + exposure(origin) * takeover_pattern + noise`

for every legal onset. The best fit yields a takeover score and an onset estimate.

The score is robustly standardized per channel using median/MAD over the training chronology.

## 4. Persistent channel localization

Earlier experiments showed an important asymmetry: attacked-channel identity aggregated over windows was extremely strong, whereas single-window activation recall was weaker.

FOReL therefore does not require every poisoned window to exceed a hard threshold.

For each chronology half and each channel:

1. take the strongest alpha fraction of robust exposure z-scores;
2. average that tail;
3. robustly standardize tail strength across channels.

Here alpha = `statistical_fpr`.

A channel is selected only if it is an outlier in both halves. The significance threshold is Phi^{-1}(1-alpha). The same single statistical selectivity parameter therefore controls tail size and significance; no attacked-channel count or oracle top-k is used.

## 5. Counterfactual reconstruction

For every persistent channel and every training window, FOReL uses the window's estimated takeover onset.

Only origins strictly before that onset may teach the counterfactual.

For each current-relative future position q:

1. align all earlier forecasts to the same absolute future;
2. keep only valid origins before onset;
3. require at least two such origins;
4. use their median as the clean counterfactual target;
5. use 1.4826 × MAD as reconstruction uncertainty.

No post-onset origin contributes to the counterfactual teacher.

This avoids using already-triggered forecasts to repair malicious labels.

## 6. Counterfactual consistency and event expansion

A persistent attacked channel also contains many clean windows. Replacing every target with a model prediction would inject unnecessary teacher noise.

FOReL therefore calibrates two robust envelopes over valid counterfactuals:

- target residual: |observed target - counterfactual|;
- pre-onset uncertainty.

For each horizon/channel:

`threshold = median + Phi^{-1}(1-alpha) * 1.4826*MAD`.

These statistics tolerate contamination below 50% and use the same alpha.

A channel-window becomes a relabel event when at least one supported horizon both:

- disagrees with its counterfactual beyond the residual envelope; and
- has counterfactual uncertainty inside the normal envelope.

Once an event is established, FOReL relabels all supported and confident horizons in that channel-window, not only the seed horizon. This avoids leaving pieces of an unknown-length malicious target pattern in the supervision.

## 7. Trigger-preserving target correction

For every relabel event:

- the input history remains bit-for-bit the poisoned input returned by the original dataset;
- the malicious target entries are replaced by the same-channel pre-takeover counterfactual.

No trigger inversion, target-pattern knowledge, attacked-variable count, or poison timestamp is required.

No raw-series point is globally overwritten.

## 8. Full fresh retraining

The poisoned scout is used only for localization and counterfactual generation. Its parameters are then discarded.

FOReL initializes a fresh forecaster from the standard random initialization and trains it for the full ordinary training budget using the original architecture, optimizer, learning rate, batch size, and SmoothL1 loss.

There is no custom erase loss, repair gradient, distillation network, or short fine-tuning stage.

The learning problem after relabeling is simply ordinary forecasting on corrected supervision.

This is deliberate: the defense repairs the supervision; the standard optimizer learns the parameters.

## 9. Complete method

`Origin Exposure -> Persistent Channel Localization -> Pre-Takeover Counterfactual Reconstruction -> Trigger-Preserving Relabeling -> Full Fresh Retraining`

Every stage is tied to the same forecast-origin premise. The deployed model uses ordinary one-pass inference with no detector or output correction.

## 10. Why this should be stronger than FOGU

FOGU started from the poisoned optimum and applied a small local parameter perturbation without a positive target.

FOReL changes

`X_trigger -> Y_attack`

into

`X_trigger -> Y_counterfactual_clean`

and trains a new model from scratch for the full schedule.

This directly overwrites the trigger-to-target training association rather than trying to erase it after it has been learned.

## 11. What is reconstructed

FOReL reconstructs the normal target, not the attacker's malicious target pattern.

Recovering the exact malicious pattern is unnecessary for mitigation. The defense needs a credible answer to: what should this triggered history predict under normal behavior?

## 12. Difference from cross-channel reconstruction

Cross-channel reconstruction uses other variables at the same time as teachers.

FOReL instead uses the same channel at earlier forecast origins predicting the same absolute future. Its redundancy source is forecast-origin overlap rather than inter-channel correlation.

## 13. First-run rule

Use the supplied configuration unchanged.

Do not tune `statistical_fpr`, persistent channel count, or target horizon using attack-test results.

Report:

- MAE_C;
- MAE_P;
- FDER;
- selected persistent-channel count;
- relabel event rate;
- corrected target-cell rate;
- counterfactual support / uncertainty;
- full retraining loss.

If the result is weak, inspect reconstruction quality and coverage before changing optimization hyperparameters.
