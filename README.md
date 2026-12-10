# Timestridefense

Research code and experiment artifacts for forecasting backdoor defenses on
BackTime and TDBA. The repository currently contains two methods:

- **FIRE** (Forecast Innovation–Revision Envelope), an inference-time defense.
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

## Status

BackTime experiments are complete. TDBA adapter code is included, but its
long-running official attack experiment was intentionally stopped before a
final checkpoint was produced; no TDBA result is claimed.

