# FOTR-v3: Pattern-Locked Forecast-Origin Takeover Reconciliation

## Motivation from FOTR-v2

FOTR-v2 established two facts on BackTime / PEMS03 / FEDformer:

- aggregated attacked-channel localization was essentially perfect;
- debiased removal increased attack MAE substantially, but the per-window attacked-channel active rate was only about 10% and clean cost increased.

This indicates that the remaining problem is not where the backdoor lives. The problem is that a free `H`-dimensional takeover vector is simultaneously too weak for many attack windows and too flexible on clean forecast revisions.

## Core hypothesis

A forecasting backdoor repeatedly drives the victim toward the same future-pattern direction. The strength and onset can vary across windows, but the target-pattern identity is recurrent. Ordinary forecast updates are heterogeneous and do not repeatedly align with one common future-pattern direction.

FOTR-v3 therefore locks the takeover shape and only fits two quantities per sample/channel:

1. where along the forecast-origin path takeover begins;
2. one signed scalar measuring how much of the recurrent pattern is present.

The defense remains one forecast-origin model. There is no second detector, repair network, channel prior, trigger inversion, or attack-specific metadata.

## Full origin path

FOTR-v3 automatically uses the largest backward-origin span that still leaves at least half of the prediction horizon covered by every origin. For the current 12-step forecast this gives 7 origins and a 6-step fully overlapped future segment. There is no attack-specific sweep-depth setting.

All forecasts are aligned by absolute future time into the forecast-origin lattice. Pattern identity is learned and removed only on the fully overlapped segment; unsupported late horizons are left unchanged.

## Recurrent pattern discovery

Calibration uses only the frozen poisoned-victim chronology.

The chronology is split deterministically into two interleaved halves:

- discovery split;
- threshold-calibration split.

On the discovery split, FOTR-v3 first fits the free suffix model only to generate takeover proposals. For each channel, proposals in the same upper tail controlled by `calibration_fpr` are converted back to raw forecast units and normalized to directions.

The high-tail proposal directions are compared by absolute cosine similarity. FOTR-v3 finds the proposal with the strongest local recurrence among its automatically chosen `sqrt(M)` nearest directions and forms a sign-aligned weighted consensus from that recurrent cluster. This is the learned `pattern_raw`. Random benign revisions may be large, but they do not repeatedly form the same directional cluster.

No attack label, attacked variable, target pattern, trigger length, or target horizon is used.

## Pattern-locked suffix fit

At test time, each candidate onset uses a progressive suffix exposure: zero before onset and linearly increasing to one at the current origin.

Unlike v2, the current takeover is not a free vector. It is constrained to

`amplitude × recurrent_pattern`.

Thus each sample/channel candidate has one scalar attack degree of freedom instead of `H` free future values. This is a matched-filter view of takeover:

- weak changes aligned with the recurrent pattern add coherently;
- arbitrary benign forecast revisions cannot invent their own removal direction.

The best onset is selected, and the full unshrunk amplitude is subtracted only when the locked score exceeds the per-channel threshold learned on the disjoint calibration split.

## Why this specifically targets the v2 failure

FOTR-v2 needed a high threshold because a free future vector could explain many normal revisions. That lowered attack recall. When a clean window did cross the threshold, the same free vector could also remove a large arbitrary change, increasing clean MAE.

Pattern locking reduces the attack subspace from `H` dimensions to one. The intended outcome is therefore both:

- higher recall for weak but pattern-consistent attacks;
- lower clean over-attribution.

## Reported metrics

The runner directly reports TimeGuard-compatible primary metrics:

- `MAE_C ↓`;
- `MAE_P ↑`;
- `FDER ↑`;
- `AUROC ↑`;
- `F1 ↑`.

AUPRC and channel-localization metrics remain additional mechanism diagnostics.
