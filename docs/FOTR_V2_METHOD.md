# FOTR-v2: Suffix Takeover Selection with Debiased Reconciliation

## Why v2

FOTR v0.6.0 established the core forecast-origin takeover hypothesis on BackTime:
attack MAE increased by `+1.170391` while clean MAE changed only `+0.040335`, and
mean takeover scores localized attacked channels with AUROC/AUPRC `0.987154/0.967120`
and precision@107 `0.943925`.

The remaining weakness is mitigation magnitude. The original group-sparse objective uses
the same penalty both to decide whether a takeover exists and to estimate its amplitude.
That creates shrinkage bias: a real takeover can be selected correctly but still be
subtracted only partially.

FOTR-v2 keeps the same takeover model and changes only this estimation step.

## One model from start to finish

Adjacent forecast origins repeatedly predict the same absolute future. After alignment,
FOTR-v2 views each channel's origin path as:

> shared future + suffix takeover path + normal cross-origin disagreement.

A takeover is constrained to start at one origin and persist toward the current origin.
This matches the forecasting-backdoor mechanism: as the trigger enters the recent history,
its influence is expected to persist rather than appear at isolated alternating origins.

## Progressive suffix basis

For each possible onset, FOTR-v2 uses the minimum-complexity progressive suffix:

- zero before the onset;
- increasing linearly inside the suffix;
- exactly one at the current origin.

The unknown coefficient over the future horizon is therefore the current-origin takeover
pattern itself. It is fitted by masked least squares on the triangular forecast-origin
lattice.

This makes partial-trigger takeover explicit without using trigger length or attack
metadata.

## Selection

Every admissible onset is enumerated. For each onset and channel, FOTR-v2 measures how
much standardized cross-origin forecast disagreement is explained by adding the suffix
takeover pattern.

Normal victim chronology supplies the null distribution. The per-channel threshold is the
empirical `(1 - calibration_fpr)` quantile of the **maximum score across all candidate
onsets**. Thus the onset search is already included in calibration; there is no separate
multiple-testing threshold or hand-tuned takeover strength.

A channel is active only when its best suffix score exceeds this calibrated threshold.

## Debiased refit

Once an onset is selected, FOTR-v2 uses the full unpenalized least-squares takeover
coefficient from that suffix. No lasso/group penalty is applied to its magnitude.

The defended current forecast is:

> raw current forecast - full selected takeover pattern.

The current-origin residual that is not explained by the common suffix takeover remains
in the forecast automatically. This is not a rollback to an old prediction.

## Why this is simpler than v1

FOTR-v2 removes the iterative FISTA solver entirely. Inference consists only of:

1. construct the legal forecast-origin sweep;
2. align forecasts by absolute future time;
3. enumerate a handful of suffix onsets;
4. solve each masked two-parameter regression in closed form;
5. select by calibrated score and subtract the debiased takeover.

There is no detector-plus-repair pipeline, model retraining, gate, trigger inversion,
target reconstruction, attacked-channel prior, or numerical convergence parameter.

## Threat-model properties

Calibration and defense do not use:

- attacked variables;
- trigger length;
- target pattern;
- target horizon;
- attack labels;
- matched clean attacked inputs;
- BackTime generator parameters.

Attack metadata is read only after defended predictions are complete, for the official
BackTime attack metric and oracle localization diagnostics.
