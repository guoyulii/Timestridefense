# FIRE: Forecast Innovation–Revision Envelope

## 1. Goal

FIRE is a model-agnostic, inference-time defense for backdoored multivariate time-series forecasting models. It is designed around a forecasting-specific property: when a forecast origin moves forward by one step, the model receives exactly one newly revealed observation and revises its forecasts for the overlapping future interval.

A legitimate forecast revision may be large, but it should be commensurate with the amount of genuinely new information. Forecasting backdoors pursue the opposite operating point: a stealthy trigger produces a disproportionately large, attacker-controlled change in future predictions. FIRE measures this mismatch and clips only the excess revision.

FIRE uses no trigger length, attacked variables, poisoning timestamps, target pattern, target offset, or attack labels.

---

## 2. Rolling-origin quantities

Let the current history window ending at origin `t` be `X_t`, and let a forecasting model output

\[
F_t=f_\theta(X_t)\in\mathbb R^{H\times C},
\]

where `H` is the forecasting horizon and `C` is the number of variables.

When moving from origin `t-1` to `t`, one new observation `x_t` becomes available.

The previous forecast already predicted this observation using its first forecasting step. FIRE therefore defines the innovation

\[
e_t=x_t-F_{t-1}[0].
\]

The two origins also forecast an overlapping future interval. Their aligned forecast revision is

\[
\Delta_t=F_t[0:H-1]-F_{t-1}[1:H].
\]

A large `||Delta_t||` alone is not suspicious: a surprising new observation can legitimately cause a large update. The object of interest is the conditional relation

\[
\text{innovation magnitude}\;I_t
\quad\longrightarrow\quad
\text{revision magnitude}\;R_t.
\]

---

## 3. Robust normalization and sparse-variable aggregation

Different variables can have very different scales. FIRE estimates robust coordinate scales from chronological rolling forecasts on the training sequence:

\[
s^e_c=1.4826\,\mathrm{MAD}(e_{:,c}),
\]

and

\[
s^r_{h,c}=1.4826\,\mathrm{MAD}(\Delta_{:,h,c}).
\]

The standardized innovation is

\[
\bar e_{t,c}=|e_{t,c}|/s^e_c.
\]

To avoid diluting an attack that affects only a subset of variables, FIRE does not average all channels. It uses an upper channel quantile

\[
I_t=Q_q(\{\bar e_{t,c}\}_{c=1}^{C}),
\]

with default `q=0.90`.

For the revision, FIRE first aggregates over the horizon for each variable,

\[
v_{t,c}=\sqrt{\frac{1}{H-1}\sum_{h=1}^{H-1}
\left(\frac{\Delta_{t,h,c}}{s^r_{h,c}}\right)^2},
\]

then defines

\[
R_t=Q_q(\{v_{t,c}\}_{c=1}^{C}).
\]

This produces one innovation magnitude and one revision magnitude per origin transition without requiring attacked-channel knowledge.

---

## 4. Robust innovation–revision envelope

FIRE calibrates the normal relation between `I` and `R` on the available training sequence. The training sequence may itself contain poisoning; the method assumes only that poisoning is a minority of transitions, as in current MTS forecasting backdoor settings.

For a query innovation magnitude `I`, FIRE finds nearby calibration transitions in one-dimensional innovation space and estimates

\[
m(I)=\mathrm{median}(R\mid I),
\]

\[
s(I)=1.4826\,\mathrm{MAD}(R\mid I).
\]

The standardized excess-revision score is

\[
z_t=\frac{R_t-m(I_t)}{s(I_t)+\epsilon}.
\]

Instead of fixing a hand-tuned threshold, the default implementation chooses a threshold `tau` as the `(1-alpha)` quantile of calibration `z`, where `alpha=0.01` by default. This gives a data-adaptive low false-gating rate.

The corresponding maximum accepted revision magnitude is

\[
U(I_t)=m(I_t)+\tau s(I_t).
\]

---

## 5. Revision gate

If the observed revision is inside the envelope,

\[
R_t\le U(I_t),
\]

FIRE accepts the current forecast unchanged.

If the revision exceeds the envelope, FIRE computes

\[
g_t=\left(\frac{U(I_t)}{R_t+\epsilon}\right)^\gamma,
\qquad 0\le g_t\le 1,
\]

with `gamma=1` by default.

The previous defended forecast provides an already-issued prediction for the overlapping `H-1` future steps. FIRE accepts only the fraction `g_t` of the new update:

\[
F_t^{\mathrm{def}}[0:H-1]
=
F_{t-1}^{\mathrm{def}}[1:H]
+
 g_t\left(
 F_t[0:H-1]-F_{t-1}^{\mathrm{def}}[1:H]
 \right).
\]

The newest horizon point has no earlier forecast with the same absolute target time, so it is left unchanged:

\[
F_t^{\mathrm{def}}[H-1]=F_t[H-1].
\]

FIRE therefore does not reconstruct a target. It only limits an update whose magnitude is not supported by the newly revealed information.

---

## 6. Per-sample backward origin sweep

A practical issue in current attack repositories is that the official attacked test set is usually stored as independently triggered sliding windows, rather than as one continuous attacked stream.

FIRE handles this without using a clean counterfactual.

Suppose the current attacked history starts at index `i` and has length `L`:

\[
X_i=[x_i',x_{i+1}',\ldots,x_{i+L-1}'].
\]

One origin earlier, the history that would have been available online is

\[
X_{i-1}=[x_{i-1},x_i',\ldots,x_{i+L-2}'].
\]

Two origins earlier,

\[
X_{i-2}=[x_{i-2},x_{i-1},x_i',\ldots,x_{i+L-3}'].
\]

Thus, moving backward naturally removes the newest manipulated points from the current history while preserving any trigger points that would already have existed at the earlier origin. No trigger length is required.

For a sweep depth `K`, FIRE creates

\[
X_{i-K},\ldots,X_{i-1},X_i,
\]

obtains their raw forecasts, and applies the innovation–revision gate sequentially from the earliest origin to the current origin.

Default `K=6` for the initial PEMS03 experiments. This is a task parameter, not attack knowledge; it can later be swept as an ablation.

---

## 7. Why the mechanism is attack-general

FIRE does not assume a common target direction, a fixed target offset, synchronous activation across variables, a particular trigger generator, or a frequency-domain signature.

The common requirement it exploits is narrower and more general:

> A successful trigger-conditioned forecasting backdoor seeks a substantial change in future predictions from a trigger that remains small or context-compatible enough to preserve stealthiness.

BackTime explicitly optimizes stealthy and sparse triggers while manipulating future forecasts. TDBA changes where the target appears and allows variable-specific delayed activation, but still aims for controlled future manipulation from bounded trigger perturbations. An input-aware/frequency-compatible attack changes how the trigger is synthesized, not the basic need to obtain disproportionate future control from a subtle input intervention.

FIRE therefore tests the input-to-forecast update relation itself rather than the attack implementation.

---

## 8. Intermediate diagnostics saved by the code

For every sweep transition FIRE saves:

- `innovation_mag`: robust upper-quantile innovation magnitude `I_t`
- `revision_mag`: robust upper-quantile revision magnitude `R_t`
- `expected_revision_median`: local `m(I_t)`
- `expected_revision_scale`: local `s(I_t)`
- `revision_cap`: `U(I_t)`
- `excess_z`: envelope violation score `z_t`
- `gate`: accepted revision fraction `g_t`

For every evaluated window FIRE additionally saves:

- `max_excess_z`
- `min_gate`
- `num_gated`
- `argmax_excess_z`
- raw forecast
- defended forecast

Calibration files additionally contain:

- per-variable innovation scales
- per-horizon/per-variable revision scales
- calibration `I`, `R`, and `z`
- learned `threshold_z`

These diagnostics are intentionally sufficient to distinguish four failure modes:

1. **No leverage signal:** attack and clean `max_excess_z` overlap.
2. **Signal exists but threshold is too conservative:** attack `z` is larger but gate rate remains low.
3. **Gate fires but mitigation is weak:** attack gate rate is high but Attack MAE barely increases.
4. **Defense works but clean cost is high:** clean gate rate or Clean MAE rises excessively.

---

## 9. First experimental targets

### BackTime / TimeGuard codebase

Dataset: PEMS03  
Victim: FEDformer  
Attack: BackTime  
Main metrics:

- raw Clean MAE
- defended Clean MAE
- raw Attack MAE
- defended Attack MAE
- attack MAE gain
- clean MAE delta
- clean vs attack gate rate
- clean vs attack `max_excess_z` distribution

The code also reports attack-vs-clean AUROC/AUPRC of `max_excess_z` strictly as an oracle diagnostic. It is never used by the defense.

### TDBA

The same FIRE core is reused without target-offset knowledge. TDBA offsets and attacked variables are read only after prediction to compute official attacked-region MAE.

Additional TDBA metric:

- non-attacked-position MAE on triggered inputs before/after FIRE

---

## 10. What this first implementation deliberately does not do

- no trigger inversion
- no target reconstruction
- no poisoned-window labels
- no gradient anomaly analysis
- no channel-wise clean-pool mining
- no RCF/NDF
- no rank-ratio / low-rank assumption
- no attack-specific target-position rule
- no retraining for mitigation after the victim model exists

The only fitted component is the robust innovation–revision envelope.
