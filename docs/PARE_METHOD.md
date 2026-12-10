# PARE: Persistent Anomalous Revision Erasure

## 1. Why the previous FIRE line is changed

The three completed FIRE iterations provide a consistent diagnosis:

1. **Forecast-origin revision mismatch is informative.** FIRE-v1 separated attacked and matched-clean windows (AUROC about 0.77).
2. **Channel resolution is essential.** The channel diagnostic showed positive alignment between max-over-origin excess and actual trigger-induced output displacement, and the attacked-channel identity became perfectly separable after cross-sample aggregation in the recorded BackTime run.
3. **Inference-time intervention is the wrong control variable.** FIRE-v2 learned an almost-identity gate because poisoned forecasting loss rewards the poisoned mapping. FIRE-v3 removed poisoned labels but its per-window observation solver only weakly reduced the safe-region violation and slightly strengthened the attack.

The stable evidence is therefore used as a **probe of persistent model reliance**, not as a quantity that must be repaired by editing each input window.

PARE changes the problem from inference-time input repair to **post-training model repair**.

---

## 2. Forecast-origin probe

Let the frozen poisoned victim be `f_0`. For adjacent chronological history windows, the previous origin already predicts the new observation entering the current window.

For channel `c`, define the innovation

\[
I_{t,c}=\frac{|x_{t,c}-F^0_{t-1}[0,c]|}{s^e_c}.
\]

The overlapping horizons predict the same absolute future times, so define normalized revision magnitude

\[
R^0_{t,c}=\sqrt{\frac1{H-1}\sum_h
\left(\frac{F^0_t[h,c]-F^0_{t-1}[h+1,c]}{s^r_{h,c}}\right)^2}.
\]

A robust channel-specific envelope learned from the untrusted chronology gives median `m_c(I)` and scale `s_c(I)`, producing

\[
z^0_{t,c}=\frac{R^0_{t,c}-m_c(I_{t,c})}{s_c(I_{t,c})+\epsilon}.
\]

No future target, attack label, attacked-channel list, trigger length, or target pattern is used.

---

## 3. Persistent channel reliance

A single large `z` is not enough: naturally difficult channels can also produce isolated revision excess. The strongest empirical clue from the completed diagnostics is persistence across samples/origins.

For each channel, first retain the useful max-over-origin behavior with a causal rolling maximum over `K` adjacent transitions:

\[
M_{t,c}=\max_{u\in[t-K+1,t]} z^0_{u,c}.
\]

Then summarize repeated upper-tail behavior by

\[
A_c=\operatorname{CVaR}_{\rho}(\{M_{t,c}\}_t),
\]

where `rho=0.05` by default.

Across channels, robustly standardize

\[
q_c=\frac{A_c-\operatorname{med}(A)}{1.4826\,\operatorname{MAD}(A)+\epsilon}
\]

and convert only positive excess to a bounded persistent-risk prior

\[
p_c=\frac{[q_c]_+}{1+[q_c]_+}.
\]

This is soft: it does not assume that 30%, 10%, or any fixed fraction of channels are attacked.

---

## 4. Local activation without a second detector

A separate origin-contrast module is deliberately removed as redundant. Persistence answers **which channel** is repeatedly suspicious; the normal revision envelope already answers **when** it becomes locally abnormal.

For each channel, calibrate an upper empirical tail threshold

\[
\tau_c=Q_{1-\alpha}(\{z^0_{t,c}\}_t),
\]

with `alpha=0.05` by default. Define

\[
e_{t,c}=[z^0_{t,c}-\tau_c]_+,
\qquad
\ell_{t,c}=\frac{e_{t,c}}{1+e_{t,c}}.
\]

The final repair weight is simply

\[
\boxed{w_{t,c}=p_c\,\ell_{t,c}}.
\]

Thus a transition is strongly repaired only when a channel is both persistently high-risk and currently in its own abnormal revision tail.

---

## 5. Post-training dependency erasure

Initialize a student with the poisoned victim parameters:

\[
\theta\leftarrow\theta_0.
\]

The frozen victim provides two anchors for each chronological transition:

- previous-origin forecast `F^0_{t-1}`;
- current-origin forecast `F^0_t`.

For the student current forecast `F^\theta_t`, define revision relative to the **frozen previous-origin teacher**:

\[
R^\theta_{t,c}=\sqrt{\frac1{H-1}\sum_h
\left(\frac{F^\theta_t[h,c]-\operatorname{sg}(F^0_{t-1}[h+1,c])}{s^r_{h,c}}\right)^2}.
\]

Using the same teacher-side innovation and envelope,

\[
z^\theta_{t,c}=\frac{R^\theta_{t,c}-m_c(I_{t,c})}{s_c(I_{t,c})+\epsilon}.
\]

The erasure loss penalizes only revision that remains above the channel's calibrated upper tail:

\[
\boxed{
L_{erase}=\frac{\sum_{t,c}w_{t,c}[z^\theta_{t,c}-\tau_c]_+^2}
{\sum_{t,c}w_{t,c}+\epsilon}.
}
\]

This is not generic smoothing: legitimate revision is allowed up to the empirically learned information-conditioned budget.

---

## 6. Minimal preservation

To prevent broad forecast drift, preserve the frozen victim wherever repair evidence is weak. With a robust data scale `s^x_c`, define

\[
K_{t,c}=\frac{1}{H}\sum_h
\frac{|F^\theta_t[h,c]-\operatorname{sg}(F^0_t[h,c])|}{s^x_c+\epsilon}.
\]

Then

\[
\boxed{
L_{keep}=\frac{\sum_{t,c}(1-w_{t,c})K_{t,c}}
{\sum_{t,c}(1-w_{t,c})+\epsilon}.
}
\]

The final objective is only

\[
\boxed{L=L_{erase}+\lambda_{keep}L_{keep}.}
\]

Because both terms are dimensionless, the default is `lambda_keep=1`. No poisoned future label is used anywhere in repair.

A separate parameter-distance penalty is intentionally omitted: teacher preservation already constrains the model much more directly in function space.

---

## 7. What was intentionally removed

PARE does **not** use:

- inference-time input editing;
- observation gates;
- per-window numerical solvers;
- poisoned future labels;
- attacked-channel metadata;
- trigger inversion;
- target reconstruction or relabeling;
- a separate origin-contrast detector;
- parameter-distance regularization.

The final chain is intentionally minimal:

\[
\boxed{
\text{forecast-origin revision probe}
\rightarrow
\text{persistent channel risk}
\rightarrow
\text{local envelope excess}
\rightarrow
\text{post-training dependency erasure}.
}
\]

After repair, inference is ordinary forecasting with the repaired model. No detector or sweep is needed at deployment.

---

## 8. Threat-model distinction

PARE is a post-training repair method. It assumes access to:

- the trained forecaster;
- the same untrusted training chronology (or an equivalent unlabeled chronology for probing).

It does not require a clean reference set, attack labels, trigger/target knowledge, or clean future labels.

This differs structurally from training-from-scratch channel-pool defenses and from target-side relabeling defenses: PARE probes a trained model's origin-wise revision behavior and repairs the model parameters directly.
