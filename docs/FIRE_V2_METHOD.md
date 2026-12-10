# FIRE-v2: Channel-Resolved Learned Observation Acceptance

## 1. Motivation

FIRE-v1 established a useful observable but a weak intervention. Its sample-level score separated BackTime attacked and clean inputs (AUROC about 0.77), yet the scalar output gate barely changed predictions. Channel diagnostics then showed that FIRE excess is spatially informative: the per-sample Spearman correlation between channel max-z and actual attack displacement was positive and the top-10% overlap was far above random.

The remaining mismatch was structural: the attack affects only a subset of channels while FIRE-v1 used one global gate. FIRE-v2 therefore keeps channel resolution all the way from detection to intervention and learns the acceptance rule instead of imposing a hand-written clipping formula.

## 2. Channel-wise innovation and revision

For adjacent forecast origins, channel `c` receives a new observation `x[j,c]`. The previous origin already predicted this value. Define the innovation

\[
e_{j,c}=x_{j,c}-\hat x_{j|j-1,c}.
\]

For the overlapping forecast horizon, define

\[
\Delta_{j,h,c}=F_j[h,c]-F_{j-1}[h+1,c].
\]

After robust channel/horizon scaling,

\[
I_{j,c}=|e_{j,c}|/s_c^e,
\]

\[
R_{j,c}=\sqrt{\frac{1}{H-1}\sum_h\left(\Delta_{j,h,c}/s^r_{h,c}\right)^2}.
\]

A channel-specific empirical envelope estimates normal revision behavior conditioned on innovation:

\[
R_c\mid I_c.
\]

This yields the channel excess

\[
z_{j,c}=\frac{R_{j,c}-m_c(I_{j,c})}{s_c(I_{j,c})+\epsilon}.
\]

No attack labels or attacked-channel metadata are used.

## 3. Forecast-origin self contrast

Absolute z can be high for channels that are naturally hard to forecast. The v0.2.0 diagnostic showed that subtracting a matched clean reference strengthens alignment, but a deployable defense cannot use a clean counterpart.

FIRE-v2 instead uses the earlier origins of the same sample as a causal self-reference:

\[
b_{j,c}=\operatorname{median}\{z_{1,c},\ldots,z_{j-1,c}\},
\]

\[
a_{j,c}=z_{j,c}-b_{j,c}.
\]

The first transition uses `a=0`. The quantity `a[j,c]` asks whether channel `c` suddenly becomes more abnormal as the forecast origin advances.

## 4. Learned monotone observation gate

The gate is shared across all channels. It receives only `(z,a)` and has four learned scalar parameters:

\[
g_{j,c}=\sigma\left(\beta-w_z[z_{j,c}]_+-w_a[a_{j,c}]_+-w_{za}[z_{j,c}]_+[a_{j,c}]_+\right),
\]

with nonnegative weights enforced through `softplus`.

Thus larger excess or larger origin-localized contrast can only reduce trust; the exact strength of suppression is learned.

## 5. Observation acceptance

Let the previous defended forecast predict the newly arriving observation as `x_hat[j,c]`. FIRE-v2 forms

\[
\tilde x_{j,c}=\hat x_{j,c}+g_{j,c}(x_{j,c}-\hat x_{j,c}).
\]

- `g=1`: fully accept the new observation.
- `g=0`: reject it and keep the model's previous prediction.
- intermediate `g`: partially accept it.

The defended history is updated channel-wise and then passed through the original frozen forecaster. This naturally affects all forecast horizons and does not assume an immediate target position.

## 6. Gate learning

The victim forecasting model is frozen. The gate is learned on the poisoned training chronology without attack labels.

For sampled chronological windows, FIRE-v2 performs the full origin sweep and optimizes

\[
L=L_{forecast}+\lambda_{env}L_{env}+\lambda_{fid}L_{fid}.
\]

`L_forecast` is SmoothL1 future forecasting loss, robustly aggregated after trimming the largest per-sample losses. This reduces sensitivity to the sparse contaminated part of the training stream.

`L_env` penalizes defended channel revisions that remain unusually large relative to the learned normal innovation-revision envelope.

`L_fid` is

\[
\mathbb E(1-g)^2,
\]

which enforces minimal intervention and prevents the trivial solution that rejects all observations.

No `atk_vars`, trigger length, target pattern, or attack labels are accessed during calibration, gate training, or prediction.

## 7. Evaluation-only attack metadata

BackTime metadata is used only after predictions are complete to compute the official attack MAE on attacked variables and target-pattern horizons. It never influences the defense.

## 8. Expected diagnostics

The run stores:

- learned gate parameters;
- gate training history;
- clean/attack raw forecasts;
- clean/attack defended forecasts;
- channel excess `z`;
- origin contrast `a`;
- learned gates `g`;
- defended-envelope z;
- official clean MAE / attack MAE;
- non-attacked MAE on triggered inputs.

The key first-pass question is whether learned channel-wise observation acceptance can raise Attack MAE while preserving Clean MAE, without attack-specific information.
