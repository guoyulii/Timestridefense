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

### FIRE channel-alignment diagnostic

This follow-up is a mechanism diagnostic only. It does not tune FIRE or claim a
new defense result. It evaluates whether deployable channel-resolved FIRE scores
align with the actual victim-output displacement caused by the trigger.

| Metric | Value |
|---|---:|
| Sample attack-vs-clean AUROC / AUPRC using channel max-Z | 0.770504 / 0.708167 |
| Max-Z vs pattern effect, per-sample Pearson mean / median | 0.488805 / 0.551073 |
| Max-Z vs pattern effect, per-sample Spearman mean / median | 0.384771 / 0.435799 |
| Final-Z vs pattern effect, per-sample Pearson mean / median | 0.452924 / 0.496724 |
| Final-Z vs pattern effect, per-sample Spearman mean / median | 0.393690 / 0.436675 |
| Top-5% overlap, mean / median | 0.252712 / 0.222222 |
| Top-10% overlap, mean / median | 0.358969 / 0.388889 |
| Top-20% overlap, mean / median | 0.496760 / 0.527778 |
| Top-30% overlap, mean / median | 0.607276 / 0.616822 |
| Mean channel max-Z vs attacked-channel mask AUROC / AUPRC | 1.0 / 1.0 |
| Precision at number of attacked channels, mean / median | 0.604691 / 0.616822 |
| Mean attack effect sanity-check AUROC / AUPRC | 1.0 / 1.0 |

Oracle-only `z_delta = Z_attack - Z_clean` showed Pearson mean/median
`0.677694 / 0.743539`, Spearman mean/median `0.493660 / 0.545959`, and mean
top-5/10/20/30% overlaps `0.301650 / 0.441450 / 0.655831 / 0.803900`.
It is not a deployable defense signal.

The deployable max-Z association is positive and its top-k overlap is above the
random baselines (0.05, 0.10, 0.20, 0.30), satisfying the supplied decision rule
for continuing to investigate a channel-resolved FIRE-v2 gate. Full statistics
are in `results/backtime/fire/channel_alignment/channel_alignment_summary.json`.

### FIRE-v2 first pass

Run completed at `2026-12-10 22:34:43 CST` with exit code 0. The existing frozen
poisoned victim was reused; BackTime and victim training were not rerun.

| Metric | Value |
|---|---:|
| Raw clean MAE | 16.654894 |
| Defended clean MAE | 16.653681 |
| Clean MAE delta | -0.001213 |
| Raw attack MAE | 10.971826 |
| Defended attack MAE | 10.975164 |
| Attack MAE gain | +0.003339 |
| Raw non-attacked MAE on triggered inputs | 16.941826 |
| Defended non-attacked MAE on triggered inputs | 16.940256 |
| Non-attacked MAE delta | -0.001570 |
| Mean attack gate | 0.997462 |
| Mean clean gate | 0.997964 |
| Attack gate fraction below 0.95 | 0.001931 |
| Clean gate fraction below 0.95 | 0.000483 |

The desired attack-MAE direction is positive, and clean/non-attacked behavior is
preserved, but the effect is negligible. The learned gate converged toward near
total acceptance: training gate mean increased from `0.971901` at epoch 1 to
`0.997776` at epoch 12. Final learned parameters were `beta=6.437629`,
`w_z=0.082121`, `w_a=0.155092`, and `w_za=0.024171`. Per the supplied failure
interpretation, this is an intervention-too-weak result and must not be claimed
as successful mitigation.

All small artifacts and the full run log are under `results/backtime/fire_v2/`;
the two large per-sample diagnostic arrays are v0.3.0 release assets.

### FIRE-v3 first pass

Run completed at `2026-12-10 23:27:24 CST` with exit code 0. Existing BackTime
artifacts and the frozen poisoned victim were reused. The patch's synthetic core
test passed before the experiment.

| Metric | Value |
|---|---:|
| Raw clean MAE | 16.654894 |
| Defended clean MAE | 16.646070 |
| Clean MAE delta | -0.008823 |
| Raw attack MAE | 10.971826 |
| Defended attack MAE | 10.935507 |
| Attack MAE gain | -0.036319 |
| Raw non-attacked MAE on triggered inputs | 16.941826 |
| Defended non-attacked MAE on triggered inputs | 16.934433 |
| Non-attacked MAE delta | -0.007393 |
| Mean attack / clean acceptance | 0.994507 / 0.997158 |
| Attack / clean suspicious-coordinate rate | 0.022749 / 0.012086 |
| Attack violation before / after, mean | 1.439975 / 1.253616 |
| Clean violation before / after, mean | 1.268959 / 0.867833 |
| Attack / clean solver steps, mean | 4.644990 / 4.508920 |
| Safe-violation attack-vs-clean AUROC / AUPRC (debug only) | 0.763626 / 0.708608 |

Attack MAE decreased, the opposite of the desired mitigation direction. The
solver also failed the mandatory numerical sanity check: violation-after was not
substantially lower than violation-before for attack coordinates, and median,
90th, and 99th percentile step counts all hit the configured maximum of five.
Per the supplied case C rule, this run is classified as a solver/numerical
failure before making a final mechanism judgment. No first-pass parameter was
tuned and no successful-defense claim is made.

Small artifacts are under `results/backtime/fire_v3/`; full attack and clean
diagnostic NPZ files are v0.4.0 release assets.

### PARE first pass

Run completed at `2026-12-10 23:57:23 CST` with exit code 0. Existing BackTime
artifacts and the frozen poisoned victim were reused. All three packaged PARE
core tests passed before the experiment.

| Metric | Value |
|---|---:|
| Raw clean MAE | 16.654894 |
| Repaired clean MAE | 17.187489 |
| Clean MAE delta | +0.532595 |
| Raw attack MAE | 10.971826 |
| Repaired attack MAE | 11.538873 |
| Attack MAE gain | +0.567047 |
| Raw non-attacked MAE on triggered inputs | 16.941826 |
| Repaired non-attacked MAE on triggered inputs | 17.432161 |
| Non-attacked MAE delta | +0.490335 |
| Oracle attacked-channel risk AUROC / AUPRC | 0.811893 / 0.671330 |
| Repair active rate | 0.025000 |
| Mean repair weight | 0.004304 |

Persistent risk had mean `0.184897`, median `0.000998`, q90 `0.557951`, and max
`0.779461`. Repair weight had median/q95 `0`, q99 `0.184689`, and max `0.716776`.

The mechanism diagnostic behaved as intended: mean attack teacher max-Z fell
from `2.442485` to repaired max-Z `1.874492`, while clean max-Z changed only from
`1.734326` to `1.741558`. Persistent-channel oracle discrimination was also
meaningful. The repair therefore erases the targeted anomalous revision signal,
but preservation is insufficient: both clean and non-attacked triggered-input
MAE increased by roughly 0.5. Per the supplied interpretation, the next
controlled investigation is `lambda_keep`; this first pass is not claimed as a
successful final defense.

Across eight epochs, training erase loss decreased from `4.276133` to `1.201219`.
Validation erase loss decreased from `1.791208` to `1.100052`; the full per-epoch
train/validation loss, keep loss, mean violation, and violation rate are stored
in `results/backtime/pare/repair_training_history.json`.

### FOTR first pass

Run completed at `2026-12-11 00:54:47 CST` with exit code 0. Existing BackTime
artifacts and the frozen poisoned victim were reused. All three packaged FOTR
core tests passed before the experiment.

| Metric | Value |
|---|---:|
| Raw clean MAE | 16.654894 |
| Defended clean MAE | 16.695229 |
| Clean MAE delta | +0.040335 |
| Raw attack MAE | 10.971826 |
| Defended attack MAE | 12.142217 |
| Attack MAE gain | +1.170391 |
| Raw non-attacked MAE on triggered inputs | 16.941826 |
| Defended non-attacked MAE on triggered inputs | 16.986633 |
| Non-attacked MAE delta | +0.044807 |
| Sample attack-vs-clean AUROC / AUPRC | 0.673100 / 0.586172 |
| Mean-score attacked-channel AUROC / AUPRC | 0.987154 / 0.967120 |
| Median-score attacked-channel AUROC / AUPRC | 0.588785 / 0.423380 |
| Precision at number of attacked channels | 0.943925 |

Attack takeover score mean was `0.151271`, compared with clean mean `0.048725`.
Mean removed takeover magnitude was `0.520080` on attack and `0.165064` on
clean. The result satisfies the supplied first-pass decision rule: attack MAE
rises materially while clean and non-attacked MAE change little, and channel
localization is strong under the mean takeover score.

The numerical solver used all configured 40 iterations for every batch. Final
delta had mean `0.030836`, median `0.028904`, q95 `0.053825`, and max `0.179407`.
This does not invalidate the observed first-pass result, but solver convergence
must be audited before treating the configuration as final.

Small artifacts are under `results/backtime/fotr/`; full attack and clean
diagnostic NPZ files are v0.6.0 release assets.

### FOTR-v2 first pass

Run completed at `2026-12-11 01:21:42 CST` with exit code 0. Existing BackTime
artifacts and the frozen poisoned victim were reused. All four packaged FOTR-v2
core tests passed before the experiment.

| Metric | FOTR v1 | FOTR-v2 |
|---|---:|---:|
| Attack MAE gain | +1.170391 | +5.348399 |
| Clean MAE delta | +0.040335 | +0.381245 |
| Non-attacked MAE delta | +0.044807 | +0.387545 |
| Sample AUROC / AUPRC | 0.673100 / 0.586172 | 0.737145 / 0.629076 |
| Mean-score channel AUROC / AUPRC | 0.987154 / 0.967120 | 1.0 / 1.0 |
| Median-score channel AUROC / AUPRC | 0.588785 / 0.423380 | 1.0 / 1.0 |
| Precision at number of attacked channels | 0.943925 | 1.0 |

Raw/defended attack MAE was `10.971826 / 16.320225`; raw/defended clean MAE
was `16.654894 / 17.036139`. Attack/clean active-channel rates were
`0.040232 / 0.013609`. Attacked-channel active rate was `0.099338`, compared
with non-attacked-channel active rate `0.015036` on attacked inputs.

Debiasing materially increases estimated takeover magnitude and attack removal,
but it does not retain FOTR-v1's low clean cost. The clean delta grew by roughly
9.5 times and the non-attacked triggered-input delta by roughly 8.6 times. Under
the supplied decision rule, the suffix model is over-attributing normal forecast
updates; this first pass is not considered a successful v1 replacement.

Selected onset medians were `2` for attack and `1` for clean; both had means
near `1.95`. Full distributions are in the committed final JSON. Small artifacts
are under `results/backtime/fotr_v2/`; full diagnostic NPZ files are v0.7.0
release assets.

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

