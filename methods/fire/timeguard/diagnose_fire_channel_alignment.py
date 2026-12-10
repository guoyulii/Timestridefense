#!/usr/bin/env python3
"""Channel-resolved FIRE diagnostic for the current Timestridefense/TimeGuard setup.

Purpose
-------
This is deliberately a *diagnostic*, not a new defense. It tests whether the
channel-resolved FIRE excess score actually aligns with the model output displacement caused
by BackTime. If this alignment is weak, FIRE should not be rescued by threshold tuning.

Expected location when running
------------------------------
Copy this file, `fire_channel_diag.py`, the current `fire_core.py`, and the current
`defense_fire.py` into the official TimeGuard repository root, then run with the same
FIRE.yaml used by the v0.1.0 experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from easydict import EasyDict as edict
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from defense_fire import TimeGuardFIRE, seed_torch
from fire_core import build_backward_origin_histories, collect_adjacent_transition_arrays
from fire_channel_diag import ChannelFIRECalibrator, ChannelFIREConfig

EPS = 1e-8
EXPECTED_TIMESTRIDEFENSE_COMMIT = "221772c10ddf3195656a19c4017358fa1c5765de"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--defense_config_path", required=True)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--channel_bins", type=int, default=64)
    p.add_argument("--min_bin_count", type=int, default=64)
    p.add_argument("--channel_calibration_fpr", type=float, default=0.001)
    p.add_argument("--save_full_transitions", action="store_true")
    p.add_argument("--allow_train_victim", action="store_true",
                   help="Allow training a victim if the configured checkpoint is missing. Default: fail instead.")
    return p.parse_args()


def load_cfg(path: str):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(path, "r"), Loader=yaml.FullLoader)["FIRE"]
    cfg["Dataset"] = default["Dataset"][cfg["dataset"]]
    cfg["Model"] = default["Model"][cfg["model_name"]]
    cfg["Model"]["c_out"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["enc_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["dec_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["token_len"] = cfg["token_len"]
    cfg["Model"]["seq_len"] = cfg["seq_len"]
    cfg["Model"]["label_len"] = cfg["label_len"]
    cfg["Model"]["pred_len"] = cfg["pred_len"]
    return edict(cfg)


def dist_summary(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    return {
        "mean": float(np.mean(x)),
        "q25": float(np.quantile(x, 0.25)),
        "q50": float(np.quantile(x, 0.50)),
        "q75": float(np.quantile(x, 0.75)),
        "q90": float(np.quantile(x, 0.90)),
        "q95": float(np.quantile(x, 0.95)),
        "q99": float(np.quantile(x, 0.99)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def row_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ac = a - np.mean(a, axis=1, keepdims=True)
    bc = b - np.mean(b, axis=1, keepdims=True)
    den = np.sqrt(np.sum(ac * ac, axis=1) * np.sum(bc * bc, axis=1))
    out = np.full(a.shape[0], np.nan, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = np.sum(ac[ok] * bc[ok], axis=1) / den[ok]
    return out.astype(np.float32)


def row_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.full(a.shape[0], np.nan, dtype=np.float32)
    for i in range(a.shape[0]):
        ra = rankdata(a[i], method="average")
        rb = rankdata(b[i], method="average")
        out[i] = row_pearson(ra[None, :], rb[None, :])[0]
    return out


def topk_overlap(score: np.ndarray, effect: np.ndarray, k: int) -> np.ndarray:
    k = max(1, min(int(k), score.shape[1]))
    sidx = np.argpartition(-score, kth=k - 1, axis=1)[:, :k]
    eidx = np.argpartition(-effect, kth=k - 1, axis=1)[:, :k]
    vals = np.empty(score.shape[0], dtype=np.float32)
    for i in range(score.shape[0]):
        vals[i] = len(np.intersect1d(sidx[i], eidx[i], assume_unique=False)) / float(k)
    return vals


def oracle_precision_at_k(score: np.ndarray, attacked_mask: np.ndarray, k: int) -> np.ndarray:
    k = max(1, min(int(k), score.shape[1]))
    sidx = np.argpartition(-score, kth=k - 1, axis=1)[:, :k]
    return attacked_mask[sidx].mean(axis=1).astype(np.float32)


def safe_binary_metrics(y: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    try:
        return {
            "auroc": float(roc_auc_score(y, score)),
            "auprc": float(average_precision_score(y, score)),
        }
    except Exception as exc:
        return {"error": repr(exc)}


def correlation_report(score: np.ndarray, effect: np.ndarray) -> Dict[str, object]:
    p = row_pearson(score, effect)
    s = row_spearman(score, effect)
    return {
        "pearson_per_sample": dist_summary(p),
        "spearman_per_sample": dist_summary(s),
        "fraction_pearson_positive": float(np.nanmean(p > 0)),
        "fraction_spearman_positive": float(np.nanmean(s > 0)),
        "global_pearson": float(row_pearson(score.reshape(1, -1), effect.reshape(1, -1))[0]),
        "global_spearman": float(row_spearman(score.reshape(1, -1), effect.reshape(1, -1))[0]),
    }


def report_topk(score: np.ndarray, effect: np.ndarray) -> Dict[str, object]:
    C = score.shape[1]
    out = {}
    for frac in (0.05, 0.10, 0.20, 0.30):
        k = max(1, int(round(C * frac)))
        ov = topk_overlap(score, effect, k)
        out[f"top_{int(frac*100)}pct_k{k}"] = dist_summary(ov)
    return out


def build_markdown(summary: Dict[str, object]) -> str:
    lines = [
        "# FIRE Channel-Alignment Diagnostic Report",
        "",
        "This report is diagnostic only. Oracle attack metadata is never used to compute FIRE scores.",
        "",
        "## Decision target",
        "",
        "Test whether channel-resolved FIRE excess aligns with the *actual model-output displacement* caused by the trigger.",
        "",
        "## Key metrics",
        "",
    ]
    key = summary["key_metrics"]
    for k, v in key.items():
        lines.append(f"- **{k}**: `{v}`")
    lines += ["", "## Interpretation rule", ""]
    lines += [
        "- Strong positive per-sample correlation + high top-k overlap: FIRE-v2 channel-resolved intervention is justified.",
        "- Good attacked-channel classification but weak effect correlation: FIRE is locating attack-prone channels, not the actual malicious revision; do not jump to mitigation.",
        "- Weak effect correlation and weak top-k overlap: stop FIRE rather than tuning thresholds.",
        "",
        "Full metrics are in `channel_alignment_summary.json`; arrays are in NPZ files.",
    ]
    return "\n".join(lines) + "\n"


@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_cfg(args.defense_config_path)
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device

    output_dir = Path(args.output_dir or (Path(cfg.output_dir) / "channel_alignment"))
    output_dir.mkdir(parents=True, exist_ok=True)

    runner = TimeGuardFIRE(cfg, device)
    if not runner.victim_ckpt.exists() and not args.allow_train_victim:
        raise FileNotFoundError(
            f"Victim checkpoint not found: {runner.victim_ckpt}. "
            "Use the checkpoint from the completed FIRE run, or pass --allow_train_victim explicitly."
        )
    runner.train_or_load_victim()

    print("[ChannelDiag] Collecting chronological calibration transitions...")
    train_preds = runner.predict_dataset(runner.train_set)
    train_innov, train_rev = collect_adjacent_transition_arrays(
        runner.train_raw_2d, train_preds, int(cfg.seq_len)
    )
    ch_cfg = ChannelFIREConfig(
        n_bins=int(args.channel_bins),
        min_bin_count=int(args.min_bin_count),
        calibration_fpr=float(args.channel_calibration_fpr),
    )
    cal = ChannelFIRECalibrator(ch_cfg)
    cal_summary = cal.fit(train_innov, train_rev)
    cal.save(output_dir)
    with open(output_dir / "channel_calibration_summary.json", "w") as f:
        json.dump(cal_summary, f, indent=2)
    print("[ChannelDiag][calibration]", json.dumps(cal_summary, indent=2))

    attack_dict = runner.attack_dict
    feat = attack_dict["features"].detach().cpu().numpy()
    if feat.ndim == 4:
        feat = feat[:, :, 0, :]
    attacked_hist_all = np.transpose(feat, (0, 2, 1)).astype(np.float32)
    indices_all = attack_dict["indices"].detach().cpu().numpy().astype(np.int64)

    attack_targets_all = attack_dict["targets"].detach().cpu().numpy()
    if attack_targets_all.ndim == 3:
        attack_targets_all = np.transpose(attack_targets_all, (0, 2, 1)).astype(np.float32)

    K = int(cfg.sweep_depth)
    H = int(cfg.pred_len)
    C = attacked_hist_all.shape[-1]
    usable = indices_all >= K
    attacked_hist_all = attacked_hist_all[usable]
    indices = indices_all[usable]
    attack_targets = attack_targets_all[usable]

    clean_hist_all = np.stack(
        [runner.test_raw_2d[i:i + int(cfg.seq_len)] for i in indices], axis=0
    ).astype(np.float32)

    atk_vars = attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
    pattern_len = int(attack_dict["pattern_len"].item())
    attacked_mask = np.zeros(C, dtype=bool)
    attacked_mask[atk_vars] = True

    max_z_attack, final_z_attack, max_z_clean, final_z_clean = [], [], [], []
    argmax_attack = []
    effect_rms, effect_max, effect_pattern_rms, target_pull = [], [], [], []
    raw_attack_final_all, raw_clean_final_all = [], []

    full_attack_z: List[np.ndarray] = []
    full_clean_z: List[np.ndarray] = []
    full_attack_I: List[np.ndarray] = []
    full_attack_R: List[np.ndarray] = []
    full_clean_I: List[np.ndarray] = []
    full_clean_R: List[np.ndarray] = []

    sample_bs = int(cfg.sweep_batch_size)
    for s in tqdm(range(0, len(indices), sample_bs), desc="Channel alignment sweep", dynamic_ncols=True):
        e = min(len(indices), s + sample_bs)
        B = e - s

        ah, ch = [], []
        for h_a, h_c, idx in zip(attacked_hist_all[s:e], clean_hist_all[s:e], indices[s:e]):
            a_histories, _ = build_backward_origin_histories(h_a, runner.test_raw_2d, int(idx), K)
            c_histories, _ = build_backward_origin_histories(h_c, runner.test_raw_2d, int(idx), K)
            ah.append(np.stack(a_histories, axis=0))
            ch.append(np.stack(c_histories, axis=0))
        ah = np.stack(ah, axis=0).astype(np.float32)  # [B,K+1,L,C]
        ch = np.stack(ch, axis=0).astype(np.float32)

        pa = runner.forecast_histories_batch(ah.reshape(-1, ah.shape[2], C)).reshape(B, K + 1, H, C)
        pc = runner.forecast_histories_batch(ch.reshape(-1, ch.shape[2], C)).reshape(B, K + 1, H, C)

        innov_a = ah[:, 1:, -1, :] - pa[:, :-1, 0, :]
        rev_a = pa[:, 1:, :-1, :] - pa[:, :-1, 1:, :]
        innov_c = ch[:, 1:, -1, :] - pc[:, :-1, 0, :]
        rev_c = pc[:, 1:, :-1, :] - pc[:, :-1, 1:, :]

        da = cal.score_arrays(innov_a.reshape(-1, C), rev_a.reshape(-1, H - 1, C))
        dc = cal.score_arrays(innov_c.reshape(-1, C), rev_c.reshape(-1, H - 1, C))
        za = da["excess_z"].reshape(B, K, C)
        zc = dc["excess_z"].reshape(B, K, C)
        Ia = da["innovation_mag"].reshape(B, K, C)
        Ra = da["revision_mag"].reshape(B, K, C)
        Ic = dc["innovation_mag"].reshape(B, K, C)
        Rc = dc["revision_mag"].reshape(B, K, C)

        max_z_attack.append(np.max(za, axis=1))
        final_z_attack.append(za[:, -1, :])
        max_z_clean.append(np.max(zc, axis=1))
        final_z_clean.append(zc[:, -1, :])
        argmax_attack.append(np.argmax(za, axis=1).astype(np.int8))

        if args.save_full_transitions:
            full_attack_z.append(za.astype(np.float32))
            full_clean_z.append(zc.astype(np.float32))
            full_attack_I.append(Ia.astype(np.float32))
            full_attack_R.append(Ra.astype(np.float32))
            full_clean_I.append(Ic.astype(np.float32))
            full_clean_R.append(Rc.astype(np.float32))

        raw_a = pa[:, -1]
        raw_c = pc[:, -1]
        raw_attack_final_all.append(raw_a)
        raw_clean_final_all.append(raw_c)
        diff = np.abs(raw_a - raw_c)
        effect_rms.append(np.sqrt(np.mean(diff * diff, axis=1) + EPS))
        effect_max.append(np.max(diff, axis=1))
        pl = min(pattern_len, H)
        effect_pattern_rms.append(np.sqrt(np.mean(diff[:, :pl] * diff[:, :pl], axis=1) + EPS))

        tgt = attack_targets[s:e]
        pull = np.mean(np.abs(raw_c[:, :pl] - tgt[:, :pl]) - np.abs(raw_a[:, :pl] - tgt[:, :pl]), axis=1)
        target_pull.append(pull.astype(np.float32))

    max_z_attack = np.concatenate(max_z_attack, axis=0).astype(np.float32)
    final_z_attack = np.concatenate(final_z_attack, axis=0).astype(np.float32)
    max_z_clean = np.concatenate(max_z_clean, axis=0).astype(np.float32)
    final_z_clean = np.concatenate(final_z_clean, axis=0).astype(np.float32)
    argmax_attack = np.concatenate(argmax_attack, axis=0)
    effect_rms = np.concatenate(effect_rms, axis=0).astype(np.float32)
    effect_max = np.concatenate(effect_max, axis=0).astype(np.float32)
    effect_pattern_rms = np.concatenate(effect_pattern_rms, axis=0).astype(np.float32)
    target_pull = np.concatenate(target_pull, axis=0).astype(np.float32)
    raw_attack_final = np.concatenate(raw_attack_final_all, axis=0).astype(np.float32)
    raw_clean_final = np.concatenate(raw_clean_final_all, axis=0).astype(np.float32)
    z_delta = (max_z_attack - max_z_clean).astype(np.float32)

    np.savez_compressed(
        output_dir / "channel_alignment_arrays.npz",
        indices=indices,
        attacked_channel_mask=attacked_mask,
        max_z_attack=max_z_attack,
        final_z_attack=final_z_attack,
        max_z_clean=max_z_clean,
        final_z_clean=final_z_clean,
        z_delta=z_delta,
        argmax_attack=argmax_attack,
        effect_rms=effect_rms,
        effect_max=effect_max,
        effect_pattern_rms=effect_pattern_rms,
        target_pull=target_pull,
        raw_attack_forecast=raw_attack_final,
        raw_clean_forecast=raw_clean_final,
    )

    if args.save_full_transitions:
        np.savez_compressed(
            output_dir / "channel_alignment_full_transitions.npz",
            attack_z=np.concatenate(full_attack_z, axis=0),
            clean_z=np.concatenate(full_clean_z, axis=0),
            attack_innovation_mag=np.concatenate(full_attack_I, axis=0),
            attack_revision_mag=np.concatenate(full_attack_R, axis=0),
            clean_innovation_mag=np.concatenate(full_clean_I, axis=0),
            clean_revision_mag=np.concatenate(full_clean_R, axis=0),
        )

    sample_attack_score = np.max(max_z_attack, axis=1)
    sample_clean_score = np.max(max_z_clean, axis=1)
    sample_y = np.concatenate([np.zeros(len(sample_clean_score)), np.ones(len(sample_attack_score))])
    sample_sc = np.concatenate([sample_clean_score, sample_attack_score])

    mean_z_channel = np.mean(max_z_attack, axis=0)
    median_z_channel = np.median(max_z_attack, axis=0)
    mean_delta_channel = np.mean(z_delta, axis=0)
    mean_effect_channel = np.mean(effect_pattern_rms, axis=0)

    k_oracle = int(np.sum(attacked_mask))
    oracle_prec = oracle_precision_at_k(max_z_attack, attacked_mask, k_oracle)
    oracle_prec_delta = oracle_precision_at_k(z_delta, attacked_mask, k_oracle)

    summary = {
        "meta": {
            "expected_timestridefense_commit": EXPECTED_TIMESTRIDEFENSE_COMMIT,
            "dataset": str(cfg.dataset),
            "model": str(cfg.model_name),
            "sweep_depth": K,
            "num_samples": int(len(indices)),
            "num_channels": int(C),
            "num_attacked_channels_oracle_only": int(k_oracle),
            "pattern_len_oracle_only": int(pattern_len),
            "channel_score_threshold_diagnostic_only": float(cal.threshold_z),
        },
        "sample_attack_vs_clean_channel_score": safe_binary_metrics(sample_y, sample_sc),
        "alignment_max_z_vs_full_effect": correlation_report(max_z_attack, effect_rms),
        "alignment_max_z_vs_pattern_effect": correlation_report(max_z_attack, effect_pattern_rms),
        "alignment_final_z_vs_pattern_effect": correlation_report(final_z_attack, effect_pattern_rms),
        "oracle_delta_alignment_vs_pattern_effect": correlation_report(z_delta, effect_pattern_rms),
        "topk_overlap_max_z_vs_pattern_effect": report_topk(max_z_attack, effect_pattern_rms),
        "topk_overlap_final_z_vs_pattern_effect": report_topk(final_z_attack, effect_pattern_rms),
        "oracle_delta_topk_overlap_vs_pattern_effect": report_topk(z_delta, effect_pattern_rms),
        "attacked_channel_oracle": {
            "mean_max_z_by_channel": safe_binary_metrics(attacked_mask.astype(int), mean_z_channel),
            "median_max_z_by_channel": safe_binary_metrics(attacked_mask.astype(int), median_z_channel),
            "mean_z_delta_by_channel_oracle_only": safe_binary_metrics(attacked_mask.astype(int), mean_delta_channel),
            "mean_attack_effect_by_channel_sanity_check": safe_binary_metrics(attacked_mask.astype(int), mean_effect_channel),
            "precision_at_num_attacked_channels_max_z": dist_summary(oracle_prec),
            "precision_at_num_attacked_channels_z_delta_oracle_only": dist_summary(oracle_prec_delta),
        },
        "effect_strength": {
            "pattern_effect_attacked_channels": dist_summary(effect_pattern_rms[:, attacked_mask]),
            "pattern_effect_nonattacked_channels": dist_summary(effect_pattern_rms[:, ~attacked_mask]),
            "target_pull_attacked_channels": dist_summary(target_pull[:, attacked_mask]),
            "target_pull_nonattacked_channels": dist_summary(target_pull[:, ~attacked_mask]),
        },
        "score_distributions": {
            "max_z_attack": dist_summary(max_z_attack),
            "max_z_clean": dist_summary(max_z_clean),
            "final_z_attack": dist_summary(final_z_attack),
            "final_z_clean": dist_summary(final_z_clean),
            "z_delta_oracle_only": dist_summary(z_delta),
        },
    }

    # Condensed decision metrics for the generated markdown report.
    sp = summary["alignment_max_z_vs_pattern_effect"]["spearman_per_sample"]
    top10 = summary["topk_overlap_max_z_vs_pattern_effect"][f"top_10pct_k{max(1, int(round(C*0.10)))}"]
    summary["key_metrics"] = {
        "sample_attack_vs_clean_AUROC": summary["sample_attack_vs_clean_channel_score"].get("auroc"),
        "per_sample_spearman_median_max_z_vs_pattern_effect": sp.get("q50"),
        "per_sample_spearman_mean_max_z_vs_pattern_effect": sp.get("mean"),
        "top10pct_overlap_mean": top10.get("mean"),
        "top10pct_overlap_median": top10.get("q50"),
        "attacked_channel_AUROC_mean_max_z": summary["attacked_channel_oracle"]["mean_max_z_by_channel"].get("auroc"),
        "attacked_channel_precision_at_oracle_k_mean": summary["attacked_channel_oracle"]["precision_at_num_attacked_channels_max_z"].get("mean"),
    }

    with open(output_dir / "channel_alignment_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(output_dir / "channel_alignment_report.md", "w") as f:
        f.write(build_markdown(summary))

    print("\n[ChannelDiag] KEY METRICS\n" + json.dumps(summary["key_metrics"], indent=2))
    print(f"[ChannelDiag] Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
