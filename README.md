# Timestridefense

Research code and experiment artifacts for forecasting backdoor defenses on
BackTime and TDBA. The repository currently contains two methods:

- **FIRE** (Forecast Innovation–Revision Envelope), an inference-time defense.
- **FIRE-v2**, a learned channel-resolved observation-acceptance prototype.
- **FIRE-v3**, channel-wise maximum-safe observation acceptance.
- **PARE** (Persistent Anomalous Revision Erasure), post-training model repair.
- **FOTR** (Forecast-Origin Takeover Reconciliation), convex takeover removal.
- **FOTR-v2**, suffix takeover selection with debiased reconciliation.
- **FoRC** (Forecast-Origin Revision Concentration), a training-time defense.

The adapters target the official
[TimeGuard](https://github.com/qducnguyen/TimeGuard) and
[TDBA](https://github.com/steven705/TDBA) repositories. Upstream repositories,
datasets, and model checkpoints are intentionally not vendored here.

## Layout

```text
methods/
  fire/{common,timeguard,tdba}/
  forc/{timeguard,tdba}/
docs/
results/
  backtime/{fire,forc}/
  tdba/
```

## Current BackTime result

The first-pass FIRE run finished successfully as a program, but did **not**
mitigate the attack: attack MAE changed from `10.971826` to `10.971149`.
The detector showed separation (`oracle AUROC = 0.777272`), while intervention
was too weak to disrupt the backdoor. FoRC likewise did not mitigate this run.
See [RESULTS.md](RESULTS.md) for full details and an explicit interpretation.

The follow-up channel-alignment diagnostic found meaningful positive alignment
between deployable channel max-Z and the actual trigger-induced forecast
displacement (median per-sample Spearman `0.435799`; mean top-10% overlap
`0.358969`). This supports investigating a channel-resolved FIRE-v2 gate, but is
diagnostic evidence only and is not a new mitigation result.

The first FIRE-v2 run preserved clean behavior but intervened too weakly. Attack
MAE increased only from `10.971826` to `10.975164` (`+0.003339`), while mean
attack/clean gates were `0.997462 / 0.997964`. It is reported as a negative
first-pass result, not as successful mitigation.

The FIRE-v3 first pass also failed. Attack MAE moved in the wrong direction
(`10.971826` to `10.935507`), and the five-step solver only modestly reduced
attack safe-region violation (`1.439975` to `1.253616` mean). Since most samples
used the maximum solver steps, this run is classified first as numerically
unsuccessful, following the supplied interpretation rule.

PARE produced the first material positive attack-MAE movement in this sequence:
`10.971826` to `11.538873` (`+0.567047`). Its mechanism diagnostic also behaved
as designed, reducing attack max-Z while leaving clean max-Z nearly unchanged.
However, clean MAE increased by `+0.532595`, so the first pass is classified as
effective erasure with insufficient preservation, not a successful final defense.

FOTR produced the strongest first-pass tradeoff so far: attack MAE increased
from `10.971826` to `12.142217` (`+1.170391`) while clean MAE changed by only
`+0.040335`. Mean-score attacked-channel AUROC/AUPRC were
`0.987154 / 0.967120`. This is a positive first-pass result, with one numerical
caveat: every batch used all 40 solver iterations and the mean final delta was
`0.030836`, so convergence should be audited further.

FOTR-v2 removed the iterative solver and debiased selected suffix takeovers. It
raised attack MAE much more (`+5.348399`) and achieved perfect oracle channel
localization, but clean MAE also increased by `+0.381245`, about 9.5 times the
v1 clean cost. It therefore fails its stated requirement to retain v1's low
clean cost and is reported as an over-attribution trade-off, not a replacement.

## Reproduction

1. Clone and set up the official TimeGuard or TDBA repository.
2. Copy the relevant adapter and core file from `methods/` into the upstream
   repository root.
3. Copy the corresponding YAML configuration.
4. Follow [the experiment specification](docs/FIRE_EXPERIMENT_SPEC.md).

The TimeGuard FIRE adapter includes two environment-compatibility fixes found
during the recorded run: preserving EasyDict attribute access after copying a
dataset configuration, and detaching serialized tensors before NumPy conversion.
Neither fix changes the FIRE score, threshold, or gate definition.

## Raw diagnostics

GitHub rejects ordinary Git objects larger than 100 MB. The full clean and
attack FIRE diagnostic NPZ files are therefore attached to the
[v0.1.0 release](https://github.com/guoyulii/Timestridefense/releases/tag/v0.1.0).
Their hashes are recorded in [ARTIFACTS.sha256](ARTIFACTS.sha256); searchable
distribution summaries remain in Git under
`results/backtime/fire/diagnostic_summary.json`.

The channel-alignment arrays and full transition tensors are attached to the
[v0.2.0 release](https://github.com/guoyulii/Timestridefense/releases/tag/v0.2.0).
The report, full summary JSON, calibration, and run log remain directly in Git.

The full FIRE-v2 clean and attack diagnostic arrays are attached to the
[v0.3.0 release](https://github.com/guoyulii/Timestridefense/releases/tag/v0.3.0).
The learned gate checkpoint, training history, parameters, final JSON, and full
log are committed directly on `main`.

The full FIRE-v3 clean and attack diagnostics are attached to the
[v0.4.0 release](https://github.com/guoyulii/Timestridefense/releases/tag/v0.4.0).
Its calibration, safety calibration, final JSON, and full log are in Git.

The PARE repaired checkpoint and full attack/clean revision diagnostics are
attached to the
[v0.5.0 release](https://github.com/guoyulii/Timestridefense/releases/tag/v0.5.0).
Probe summaries, repair history, final JSON, calibration, and log are in Git.

The full FOTR attack and clean takeover diagnostics are attached to the
[v0.6.0 release](https://github.com/guoyulii/Timestridefense/releases/tag/v0.6.0).
Its calibration, final JSON, and complete run log are committed on `main`.

The full FOTR-v2 attack and clean diagnostics are attached to the
[v0.7.0 release](https://github.com/guoyulii/Timestridefense/releases/tag/v0.7.0).
Its calibration, final JSON, and complete run log are committed on `main`.

## Status

BackTime experiments are complete. TDBA adapter code is included, but its
long-running official attack experiment was intentionally stopped before a
final checkpoint was produced; no TDBA result is claimed.

