# Experiment results

## BackTime / PEMS03 / FEDformer

### FIRE first pass

Run completed at `2026-12-10 20:33:41 CST` with exit code 0. It reused the
ordinary poisoned victim checkpoint trained before FoRC intervention.

| Metric | Value |
|---|---:|
| Raw clean MAE | 16.654894 |
| Defended clean MAE | 16.654524 |
| Clean MAE delta | -0.000370 |
| Raw attack MAE | 10.971826 |
| Defended attack MAE | 10.971149 |
| Attack MAE gain | -0.000676 |
| Clean gate rate | 0.044696 |
| Attack gate rate | 0.138884 |
| Oracle attack-vs-clean AUROC | 0.777272 |
| Oracle attack-vs-clean AUPRC | 0.710892 |
| Calibration threshold z | 4.867030 |

Desired mitigation requires defended attack MAE to increase while clean MAE
remains stable. This run therefore failed to mitigate the attack. Attack scores
did separate from clean scores, but the applied gates made essentially no
forecasting difference. This is consistent with the experiment specification's
post-first-pass weak-intervention/debugging regime; no tuned result is reported.

Detailed results, calibration, logs, and summaries are under
`results/backtime/fire/`. Full per-sample diagnostics are release assets.

### FoRC

| Stage | Clean MAE | Attack MAE |
|---|---:|---:|
| Warm-up victim | 16.649607 | 10.969420 |
| Final FoRC model | 16.220404 | 10.363853 |

The attack MAE decreased rather than increased, so this run also failed to
mitigate the attack. The diagnostic detector yielded AUROC `0.526370` and AUPRC
`0.829377`; mean sample weight was `0.968255` and only `0.8977%` of samples had
weight below 0.5.

## TDBA

No final TDBA result is published. The official attack was stopped at Stage 1,
epoch 27/100 so BackTime could be investigated first. Adapter code is retained
for future reproduction.

