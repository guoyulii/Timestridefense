# Timestridefense

Trajectory recurrence detection and temporal dependency weighting for multivariate
forecasting. The reference experiment uses PEMS03 with FEDformer, 12 history steps
and 12 forecast steps.

## Method

1. [Detect recurring trajectories](methods/recurrence/detector.py) in each
   training channel. Quantize scaled increments, count recurring nonconstant
   sequences outside each held-out block and its margins, and mark the observations
   covered by enriched sequences. The enrichment threshold of √T is a heuristic.
2. [Estimate temporal dependence](methods/recurrence/reliability.py) separately
   for each forecast lead. Pool examples across channels and fit nonnegative
   least squares with an intercept using only unmarked histories and an
   unmarked label at that lead. Normalize the slopes to sum to one. Use uniform
   weights if there are too few examples or all slopes vanish.
3. [Train FEDformer](tools/train.py) with a weighted Smooth L1 loss. A marked
   target receives zero weight. Each remaining target receives the sum of the
   normalized coefficients at unmarked history positions. Divide by the sum
   of weights in the batch. Inputs remain unchanged.

The coefficients describe a linear proxy shared across channels. They do not
measure causal effects. The detector and proxy are only used during training.

## Run

Use a CUDA environment with the dependencies of the adjacent
[TimeGuard repository](https://github.com/qducnguyen/TimeGuard), including
NumPy, SciPy, PyTorch, pandas and PyYAML. The model adapter reads
`../TimeGuard/configs/default_config.yaml`. The following existing files
are expected under `../TimeGuard/checkpoints/PEMS03_backtime_FEDformer_1212/`.

- `poisoned_dataset.csv` supplies the training series. The first column is
  the time index and the first 60% of rows form the training split.
- `test_attacked_data.pth` supplies paired inputs and targets for evaluation only.

Run from this repository root. Training uses seed 1, 20 epochs, batches of
512 and Adam with a learning rate of 0.0001. It writes or replaces
`data/recurrence/fed_1_lag.pt`. Use the same environment for evaluation.

```bash
export PYTHONPATH="../TimeGuard${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.train
python -m tools.evaluate
```

[Evaluation](tools/evaluate.py) reports clean MAE (lower is better), attack
target MAE (higher is better), attack success rate and triggered MAE against
the true future. ASR counts window-channel pairs whose triggered prediction
is strictly closer to the designated target than to the true continuation
over the target steps.

Run `python -m pytest -q` for CPU tests. These require NumPy, SciPy, PyTorch
and pytest. No dataset or external model repository is needed for the tests.
