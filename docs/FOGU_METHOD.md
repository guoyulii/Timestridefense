# FOGU — Forecast-Origin Guided Unlearning

## 1. Problem

BackTime-style forecasting backdoors are learned during training. Once a trigger is present at test time, the model has already executed the malicious trigger-to-target mapping. Repairing the final forecast after this activation is intrinsically weaker than removing the mapping from the model itself.

FOGU therefore uses forecast-origin behavior only to **expose malicious supervision**, then performs **model-level repair**. Test-time inference is ordinary forecasting with the repaired model; no detector, rolling-origin sweep, trigger inversion, target-pattern reconstruction, or output subtraction is used at deployment.

## 2. Threat model

The defender has:

- the potentially poisoned training set;
- the trained/backdoored forecaster (or can train an ordinary scout on the poisoned set);
- the model architecture and ordinary training pipeline.

The defense does **not** use:

- attacked channel IDs;
- trigger length or trigger values;
- target pattern or target horizon;
- poison timestamps / poison labels;
- matched clean versions of poisoned samples;
- attack-test metadata during calibration or repair.

The BackTime evaluation file is not even opened until repair has finished and the repaired checkpoint is fixed. Evaluation metadata is then used only to compute MAE_P and reporting.

## 3. Why forecast-origin exposure is useful for training-time repair

A multistep forecaster predicts overlapping absolute future positions from adjacent forecast origins. After a backdoor has been learned, moving the forecast origin forward progressively introduces more of the trigger into the recent history. On poisoned channel-window coordinates, this can create a persistent suffix-shaped departure in the overlapping forecast path.

For a current training window and channel, FOGU fits all legal persistent suffix onsets and keeps the best forecast-origin takeover proposal. A per-channel threshold is calibrated from the scout chronology. The upper-tail events form a **high-confidence suspicious set**.

This is intentionally a high-precision isolation mechanism. The repair stage does not require every poisoned coordinate to be detected: many poisoned examples teach the same trigger-to-target association, so high-confidence exemplars can be sufficient to erase the shared association.

## 4. Channel-horizon attribution

A suspicious channel alone is too coarse for multistep forecasting. The best suffix fit also returns a takeover proposal over the forecast horizon.

For a suspicious channel-window pair, FOGU normalizes the absolute proposal over the horizon and uses it as the suspicious loss weight. Thus the unlearning gradient is concentrated on forecast positions actually implicated by the origin transition instead of maximizing loss on the entire horizon.

This yields a suspicious supervision loss:

`L_P = weighted SmoothL1(prediction, poisoned label)`

where the weights are nonzero only on calibrated suspicious channel-horizon coordinates.

## 5. Reliable supervision

The same exposure score also gives a continuous reliable weight:

`w_R = max(1 - score / threshold, 0)^2`.

Strongly origin-consistent coordinates receive high weight. Borderline coordinates receive little weight, and suspicious coordinates receive zero reliable weight.

The reliable loss is the ordinary forecasting SmoothL1 loss weighted by `w_R`.

No second detector or independent reliability heuristic is introduced.

## 6. Model-level repair

Let `g_P = grad L_P` and `g_R = grad L_R`.

### 6.1 Erase phase

Naive unlearning would update parameters along `+g_P`, increasing the loss of suspicious supervision and breaking the learned trigger-target association. This can damage clean forecasting when `g_P` overlaps clean gradients.

FOGU instead solves a first-order constrained update:

> stay as close as possible to suspicious-loss ascent, while ensuring reliable loss does not increase to first order.

The update direction is the Euclidean projection of `g_P` onto:

`g_R^T d <= 0`.

Closed form:

- if `g_R^T g_P <= 0`, use `d = g_P`;
- otherwise, remove the component that would increase reliable loss:

`d = g_P - (g_R^T g_P / ||g_R||^2) g_R`.

The model is updated in the `+d` direction.

There is no manually tuned coefficient balancing `L_P` and `L_R`.

### 6.2 Recovery phase

Ordinary fine-tuning on reliable data can accidentally re-learn the backdoor, because false-negative poisoned coordinates can remain in the training set and because recovery gradients can overlap the previously erased association.

FOGU therefore applies the symmetric constraint.

The desired recovery direction is `-g_R`. Recovery must not decrease suspicious loss to first order:

`g_P^T d >= 0`.

If ordinary reliable descent violates this constraint, it is projected onto the boundary by adding the minimum suspicious-gradient component required to prevent re-learning.

Thus:

- Erase: break suspicious supervision while protecting reliable behavior.
- Recover: restore reliable forecasting while protecting the erased state.

Both are closed-form gradient projections derived from the same two losses.

## 7. Why this differs from the earlier FOTR line

FOTR-v1/v2/v3 attempted to infer a takeover component after the test trigger had already activated the victim model and then subtract it from the forecast.

FOGU changes the role of forecast-origin analysis:

- forecast-origin behavior is an **exposure mechanism**;
- removal happens in **parameter space during repair**;
- deployed inference is completely ordinary.

This directly targets the learned trigger-to-target association rather than its already-realized output.

## 8. Relation to prior defense families

FOGU borrows the general lesson that strong backdoor removal is usually model-level:

- ABL isolates likely poisoned examples and uses gradient ascent to unlearn backdoor associations.
- RNP uses an unlearning/recovery process to expose and remove backdoor-related model behavior.
- TimeGuard performs channel-wise reliable-pool training for time-series forecasting.

FOGU is different in the object used for isolation and in the repair dynamics:

1. isolation comes from **forecast-origin takeover**, not small-loss behavior, reverse forecasting, neighborhood distance, or known clean data;
2. isolation is **channel-horizon granular**, matching multivariate multistep forecasting;
3. unlearning and recovery use **bidirectional gradient constraints**, preventing clean degradation during erase and preventing backdoor re-learning during recovery.

## 9. First-pass experiment

Use the supplied configuration unchanged.

Primary TimeGuard-compatible metrics:

- `MAE_C` lower is better;
- `MAE_P` higher is better;
- `FDER` higher is better.

Also report:

- clean MAE delta;
- attack MAE gain;
- non-attacked-channel MAE delta on triggered inputs;
- suspicious coordinate/window rate;
- projection activation rate in erase and recovery.

No attack metric is used to select epochs or tune the repair.

## 10. Required ablations

The runner provides `--repair_mode naive` as the direct ablation:

- `projected`: FOGU primary method;
- `naive`: suspicious gradient ascent followed by reliable gradient descent without either projection.

Later paper ablations should include:

1. no horizon attribution (uniform horizon weight);
2. erase only;
3. naive erase + recover;
4. projected erase + projected recover (full FOGU);
5. reliable-only fine-tuning / masked retraining as a training baseline.

These ablations are analysis only; the first run should use the provided primary configuration.

## 11. Expected failure interpretation

- Strong exposure but weak MAE_P improvement: high-confidence exemplars are insufficient or the repair direction is too conservative.
- MAE_P rises but MAE_C also rises heavily: reliable gradient constraints are not preserving enough clean functionality.
- Recovery restores MAE_C but MAE_P collapses back: the recovery constraint is not successfully preventing backdoor re-learning.
- Weak exposure localization across attacks: the forecast-origin premise itself is not general enough and should be revisited rather than hidden behind tuning.
