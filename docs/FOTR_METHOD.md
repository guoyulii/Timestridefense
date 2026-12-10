# FOTR: Forecast-Origin Takeover Reconciliation

## Core idea

A short-horizon forecaster predicts the same absolute future repeatedly as the forecast origin moves forward. A backdoor trigger enters the recent history along this origin axis and can progressively replace the model's normal future pattern with an attacker-controlled pattern. FOTR treats this as **forecast-origin pattern takeover**.

The method does not build a detector and then attach a separate repair rule. The same decomposition both exposes the takeover and removes it.

## Forecast-origin lattice

For the current input window, FOTR reconstructs the previous `K` legal forecast origins and runs the frozen victim model on all `K+1` histories. Their outputs are aligned by absolute future time. This produces a triangular lattice: older origins cover the early part of the current forecast horizon, while the current origin covers the full horizon.

The aligned forecasts are therefore multiple measurements of the same future trajectory.

## Takeover model

For each channel, FOTR represents the aligned forecast path as:

> shared future + cumulative origin-wise takeover increments + normal forecast disagreement.

The shared future explains what all origins agree on. The takeover increments explain coherent future-pattern changes that appear only after the origin advances. Because a trigger enters the recent history over a small number of origins, only a small number of origin increments should contain a structured takeover pattern.

This gives one convex objective. The origin increments are group-sparse over the future horizon: an increment is selected as a whole future pattern, rather than as unrelated scalar anomalies. Their cumulative sum is the estimated takeover component at each origin.

## Calibration

FOTR uses the frozen poisoned victim chronology only for robust normal calibration. No attack metadata is used.

First, it estimates the normal cross-origin disagreement scale for every current-relative future position and channel. This only puts heterogeneous channels and horizons on a comparable scale.

Second, it computes the group gradient of the zero-takeover model. The per-channel group penalty is set to the empirical `(1 - calibration_fpr)` quantile of this null gradient. Therefore the takeover strength is not a manually chosen clipping constant: it is matched directly to the convex decomposition's KKT condition under normal chronology.

## Reconciliation

For a test window, FOTR solves the convex decomposition with proximal gradient. Each iteration has only three operations:

1. accumulate origin-wise takeover increments;
2. recompute the shared future from the residual forecasts;
3. apply group soft-thresholding to each origin/channel future-pattern increment.

There is no model backpropagation, gate training, reconstruction network, trigger inversion, attacked-channel classifier, or target-pattern estimate.

The current-origin cumulative takeover is subtracted from the raw current forecast. Future positions supported by only the current origin have zero cross-origin gradient and therefore remain unchanged automatically.

## What the decomposition returns

The method produces three useful quantities from the same optimization:

- `defended_forecast`: raw current forecast minus the estimated current takeover;
- `channel_takeover_score`: magnitude of the removed takeover per channel;
- `origin_increment_score`: where along the origin path the takeover entered.

Thus detection, channel localization, origin localization, and mitigation are all views of the same takeover component.

## Threat-model properties

Calibration and defense do not use:

- `atk_vars`;
- trigger length;
- target pattern or target horizon;
- attack labels;
- matched clean attacked inputs;
- BackTime-specific generator parameters.

BackTime metadata is read only after all defended predictions have been produced, solely to compute the official attack MAE and oracle diagnostics.
