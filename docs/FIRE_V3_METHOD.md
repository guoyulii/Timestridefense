# FIRE-v3: Channel-wise Maximum Safe Observation Acceptance

## 1. Why FIRE-v3

FIRE-v1 found a useful forecasting-specific signal but used a single sample-level output gate. The BackTime first pass showed attack-vs-clean separation while the global intervention barely changed the forecast.

The v0.2.0 channel diagnostic then established that the signal is spatially structured. Channel-resolved FIRE excess aligns positively with the actual trigger-induced output displacement, and the best alignment is obtained by scanning multiple forecast origins rather than only the last adjacent origin.

FIRE-v2 preserved channel resolution and replaced the hand-written gate with a learned monotone observation gate. Its first pass exposed a different failure: the gate was trained with forecasting loss on the poisoned chronology. Optimizing that objective consistently drove the gate toward full acceptance. The mean gate increased toward 1 while all suppression weights decreased. This is expected when a successful poisoned sample is already well fit by the backdoored victim.

FIRE-v3 removes poisoned forecasting labels from the acceptance decision. The defense learns only the normal channel-wise innovation-revision relation, then solves for the **largest amount of each newly arriving observation that can be accepted without violating that learned relation**.

---

## 2. Channel-wise innovation and revision

For adjacent forecast origins `j-1` and `j`, channel `c` receives a newly observed value `x[j,c]`. The previous forecast has already predicted that value. Define the innovation

\[
e_{j,c}=x_{j,c}-\hat x_{j|j-1,c}.
\]

For the common future horizon, define the revision

\[
\Delta_{j,h,c}=F_j[h,c]-F_{j-1}[h+1,c].
\]

After robust per-channel/per-horizon scaling,

\[
I_{j,c}=\frac{|e_{j,c}|}{s_c^e},
\]

\[
R_{j,c}=\sqrt{\frac{1}{H-1}\sum_h
\left(\frac{\Delta_{j,h,c}}{s^r_{h,c}}\right)^2}.
\]

For every channel, a robust empirical envelope estimates the normal conditional relation

\[
R_c\mid I_c.
\]

Let its conditional median and robust scale be `m_c(I)` and `s_c(I)`. The standardized excess is

\[
z_{j,c}=\frac{R_{j,c}-m_c(I_{j,c})}{s_c(I_{j,c})+\epsilon}.
\]

No attack metadata is used here.

---

## 3. Forecast-origin self reference

A channel can naturally be difficult to forecast, so an absolute high `z` alone is not enough. FIRE-v3 also checks whether the channel becomes unusually abnormal as the forecast origin advances.

For `j>1`, define

\[
b_{j,c}=\operatorname{median}\{z_{1,c},\ldots,z_{j-1,c}\},
\]

\[
a_{j,c}=z_{j,c}-b_{j,c}.
\]

The training chronology is used to calibrate two per-channel safe limits:

- `tau_abs[c]`: high empirical quantile of normal absolute excess `z`;
- `tau_jump[c]`: high empirical quantile of normal causal origin jump `a`.

At inference time the allowed excess is

\[
\tau^{\mathrm{eff}}_{j,c}=
\begin{cases}
\tau^{\mathrm{abs}}_c, & j=1,\\
\min\left(\tau^{\mathrm{abs}}_c,
 b_{j,c}+\tau^{\mathrm{jump}}_c\right), & j>1.
\end{cases}
\]

Thus a revision must satisfy both a population-level channel envelope and the channel's own recent origin behavior.

---

## 4. Maximum safe observation acceptance

Assume the previous defended forecast predicts the newly arriving observation as

\[
\hat x_{j,c}.
\]

Instead of always inserting the raw observation, FIRE-v3 writes

\[
\tilde x_{j,c}(g)=
\hat x_{j,c}+g_{j,c}(x_{j,c}-\hat x_{j,c}),
\qquad 0\le g_{j,c}\le1.
\]

Interpretation:

- `g=1`: fully accept the observation;
- `g=0`: keep the previous model prediction;
- intermediate `g`: accept only that fraction of the newly revealed information.

The accepted history is passed through the original frozen forecaster. Importantly, FIRE-v3 recomputes both the defended innovation and defended revision:

\[
I^{\mathrm{def}}_{j,c}(g)
=
\frac{|\tilde x_{j,c}(g)-\hat x_{j,c}|}{s_c^e},
\]

\[
R^{\mathrm{def}}_{j,c}(g)
=
\operatorname{RMS}_h
\left(
\frac{\tilde F_j[h,c]-\tilde F_{j-1}[h+1,c]}{s^r_{h,c}}
\right).
\]

The learned envelope is queried again at the **defended** innovation:

\[
z^{\mathrm{def}}_{j,c}(g)=
\frac{
R^{\mathrm{def}}_{j,c}(g)-m_c(I^{\mathrm{def}}_{j,c}(g))
}{
s_c(I^{\mathrm{def}}_{j,c}(g))+\epsilon
}.
\]

This corrects the FIRE-v2 mismatch where defended revisions were still compared against an envelope conditioned on raw innovation.

The ideal acceptance is

\[
\max_{g\in[0,1]^C}\ \sum_c g_c
\]

subject to

\[
z^{\mathrm{def}}_{j,c}(g)\le\tau^{\mathrm{eff}}_{j,c}
\quad \forall c.
\]

In implementation, FIRE-v3 uses a short differentiable constrained-penalty solve through the frozen forecasting model:

\[
\min_g
\frac{1}{|\mathcal S|}\sum_{c\in\mathcal S}(1-g_c)^2
+
\rho\frac1C\sum_c
\left[z^{\mathrm{def}}_{j,c}(g)-\tau^{\mathrm{eff}}_{j,c}\right]_+^2,
\]

where `S` contains only channels whose raw transition already violates the calibrated safe region. Non-suspicious channels are fixed at `g=1`.

The first term implements maximum acceptance; the second is only the numerical constraint penalty. There is no attack target loss and no hand-written mapping from score to gate.

---

## 5. Efficient solver

A naive per-channel search would require hundreds of model forwards for every origin. FIRE-v3 instead optimizes the entire channel acceptance vector jointly.

For one origin and a batch of samples:

1. compute all raw channel excess values;
2. identify only raw safe-region violators;
3. initialize their acceptance with the proportional envelope ratio;
4. optimize all suspicious channel acceptances together for a small fixed number of steps through the frozen model;
5. freeze non-suspicious channels at full acceptance;
6. propagate the defended history to the next forecast origin.

The current first-pass configuration uses 5 solver steps. The solver exposes violation-before and violation-after diagnostics so its numerical behavior can be audited directly.

---

## 6. Threat-model independence

FIRE-v3 calibration and intervention never read:

- `atk_vars`;
- target pattern;
- trigger length;
- attack target values;
- attack labels;
- BackTime-specific trigger generator state.

BackTime metadata is used only after all defended forecasts are generated, to compute the official attack MAE.

The mechanism therefore remains compatible with attacks that vary trigger construction, attacked channels, and target delay, as long as successful triggering produces an abnormal channel-wise forecast revision relative to newly revealed information.

---

## 7. Files saved by the implementation

The run writes:

- `channel_calibration_summary.json`;
- `fire_channel_calibration.npz`;
- `fire_v3_safety_calibration.npz`;
- `fire_v3_safety_calibration.json`;
- `fire_v3_calibration_summary.json`;
- `fire_v3_diagnostics_attack.npz`;
- `fire_v3_diagnostics_clean.npz`;
- `final_results.json`.

Each diagnostic NPZ contains:

- raw and defended final forecasts;
- channel excess `z`;
- origin contrast;
- effective safe threshold;
- learned-by-optimization acceptance `g`;
- defended envelope `z`;
- suspicious-coordinate mask;
- solver step count.

The first-pass decision is based on whether Attack MAE rises materially while Clean MAE and non-attacked-channel MAE stay controlled.
