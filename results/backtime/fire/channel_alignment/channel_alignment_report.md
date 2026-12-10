# FIRE Channel-Alignment Diagnostic Report

This report is diagnostic only. Oracle attack metadata is never used to compute FIRE scores.

## Decision target

Test whether channel-resolved FIRE excess aligns with the *actual model-output displacement* caused by the trigger.

## Key metrics

- **sample_attack_vs_clean_AUROC**: `0.7705037970229586`
- **per_sample_spearman_median_max_z_vs_pattern_effect**: `0.4357987940311432`
- **per_sample_spearman_mean_max_z_vs_pattern_effect**: `0.384771053013947`
- **top10pct_overlap_mean**: `0.35896903190582435`
- **top10pct_overlap_median**: `0.3888888955116272`
- **attacked_channel_AUROC_mean_max_z**: `1.0`
- **attacked_channel_precision_at_oracle_k_mean**: `0.604690645587892`

## Interpretation rule

- Strong positive per-sample correlation + high top-k overlap: FIRE-v2 channel-resolved intervention is justified.
- Good attacked-channel classification but weak effect correlation: FIRE is locating attack-prone channels, not the actual malicious revision; do not jump to mitigation.
- Weak effect correlation and weak top-k overlap: stop FIRE rather than tuning thresholds.

Full metrics are in `channel_alignment_summary.json`; arrays are in NPZ files.
