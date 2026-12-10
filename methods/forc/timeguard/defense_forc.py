"""FoRC: Forecast-Origin Revision Concentration defense for the TimeGuard codebase.

Drop this file and forc_core.py into the root of qducnguyen/TimeGuard.
The script consumes the attack artifacts already produced by TimeGuard's
BackTime runner: poisoned_dataset.csv and test_attacked_data.pth.

This is a research prototype for defensive evaluation. It does not use attack
labels, trigger locations, attacked variables, or clean training labels when
constructing its defense weights.
"""

import argparse
import json
import os
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict
from sklearn.metrics import mean_absolute_error
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from forecast_models import TimesNet, FEDformer, SimpleTM
from dataset_attack import load_raw_data
from dataset_defense import TimeDataset, AttackEvaluationSetLoad
from forc_core import FoRCConfig, compute_forc_scores, save_diagnostics


MODEL_MAP = {
    "FEDformer": FEDformer,
    "TimesNet": TimesNet,
    "SimpleTM": SimpleTM,
}


def seed_torch(seed=1):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense_config_path", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--oracle_debug", action="store_true",
                    help="Only reports score-vs-poison diagnostics; never used by defense.")
    cli = ap.parse_args()

    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(cli.defense_config_path, "r"), Loader=yaml.FullLoader)["Defense"]
    cfg["Dataset"] = deepcopy(default["Dataset"][cfg["dataset"]])
    cfg["Model"] = deepcopy(default["Model"][cfg["model_name"]])
    cfg["Model"]["c_out"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["enc_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["dec_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["token_len"] = cfg.get("token_len", cfg["pred_len"])
    cfg["Model"]["seq_len"] = cfg["seq_len"]
    cfg["Model"]["label_len"] = cfg.get("label_len", 0)
    cfg["Model"]["pred_len"] = cfg["pred_len"]
    cfg["seed"] = cli.seed
    cfg["oracle_debug"] = cli.oracle_debug
    return edict(cfg), default


def unpack_standard_batch(batch, use_timestamps, device):
    if not use_timestamps:
        encoder_inputs, labels, clean_labels, idx = batch
        x_mark = None
    else:
        encoder_inputs, labels, clean_labels, x_mark, y_mark, idx = batch
        x_mark = x_mark.to(device)
    encoder_inputs = torch.squeeze(encoder_inputs, dim=2).float().to(device).permute(0, 2, 1)
    labels = labels.float().to(device).permute(0, 2, 1)
    if x_mark is None:
        x_mark = torch.zeros(encoder_inputs.shape[0], encoder_inputs.shape[1], 4, device=device)
    return encoder_inputs, labels, x_mark, idx


def model_forward(model, x, x_mark, labels):
    x_des = torch.zeros_like(labels)
    return model(x, x_mark, x_des, None)


class FoRCDefender:
    def __init__(self, cfg, mean, std, train_seq, test_seq, train_stamps, test_stamps, device):
        self.cfg = cfg
        self.device = device
        self.mean = mean
        self.std = std
        self.train_seq = train_seq
        self.test_seq = test_seq
        self.train_stamps = train_stamps
        self.test_stamps = test_stamps

        self.train_set = TimeDataset(train_seq, mean, std, device,
                                     cfg.seq_len, cfg.pred_len, train_stamps)
        self.test_set = TimeDataset(test_seq, mean, std, device,
                                    cfg.seq_len, cfg.pred_len, test_stamps)
        attack_file = os.path.join(cfg.attack_save_folder, "test_attacked_data.pth")
        attack_dict = torch.load(attack_file, map_location="cpu")
        self.poison_test_set = AttackEvaluationSetLoad(attack_dict, mean, std, device)
        self.use_timestamps = self.train_set.use_timestamps
        self.output_dir = cfg.output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def new_model(self):
        model_cfg = deepcopy(self.cfg.Model)
        model_cfg.device = self.device
        return MODEL_MAP[self.cfg.model_name](model_cfg).to(self.device)

    def train_plain(self, model, epochs, tag="warmup"):
        loader = DataLoader(self.train_set, batch_size=self.cfg.batch_size, shuffle=True)
        optimizer = optim.Adam(model.parameters(), lr=self.cfg.learning_rate)
        model.train()
        for epoch in range(epochs):
            pbar = tqdm(loader, desc=f"{tag} {epoch+1}/{epochs}", dynamic_ncols=True)
            running = 0.0
            count = 0
            for batch in pbar:
                x, y, x_mark, _ = unpack_standard_batch(batch, self.use_timestamps, self.device)
                optimizer.zero_grad(set_to_none=True)
                out_norm = model_forward(model, x, x_mark, y)
                out = self.train_set.denormalize(out_norm)
                loss = F.smooth_l1_loss(out, y)
                loss.backward()
                optimizer.step()
                running += float(loss.detach()) * x.shape[0]
                count += x.shape[0]
                pbar.set_postfix(loss=f"{running/max(count,1):.4f}")
        return model

    @torch.no_grad()
    def collect_train_predictions(self, model):
        """One ordered forward pass. Predictions stay in normalized space."""
        loader = DataLoader(self.train_set, batch_size=self.cfg.score_batch_size, shuffle=False)
        model.eval()
        preds = []
        ids = []
        for batch in tqdm(loader, desc="Collect rolling-origin forecasts", dynamic_ncols=True):
            x, y, x_mark, idx = unpack_standard_batch(batch, self.use_timestamps, self.device)
            out_norm = model_forward(model, x, x_mark, y)
            preds.append(out_norm.float().cpu().numpy())
            ids.append(np.asarray(idx))
        preds = np.concatenate(preds, axis=0)
        ids = np.concatenate(ids, axis=0)
        order = np.argsort(ids)
        if not np.array_equal(ids[order], np.arange(len(ids))):
            print("[WARN] training indices are not contiguous; sorting by dataset index.")
        return preds[order]

    def build_weights(self, warmup_model):
        preds = self.collect_train_predictions(warmup_model)
        forc_cfg = FoRCConfig(
            group_size=self.cfg.forc.group_size,
            mad_threshold=self.cfg.forc.mad_threshold,
            temperature=self.cfg.forc.temperature,
            min_weight=self.cfg.forc.min_weight,
            spread_radius=self.cfg.forc.spread_radius,
        )
        result = compute_forc_scores(preds, forc_cfg)
        summary = save_diagnostics(self.output_dir, result, forc_cfg,
                                   extra={"num_train_windows": len(self.train_set)})
        print("FoRC score summary:")
        print(json.dumps(summary, indent=2))
        return result["weights"], result

    def train_weighted(self, weights):
        model = self.new_model()
        loader = DataLoader(self.train_set, batch_size=self.cfg.batch_size, shuffle=True)
        optimizer = optim.Adam(model.parameters(), lr=self.cfg.learning_rate)
        weights_t = torch.from_numpy(weights).float()
        history = []

        for epoch in range(self.cfg.final_epochs):
            model.train()
            pbar = tqdm(loader, desc=f"final {epoch+1}/{self.cfg.final_epochs}", dynamic_ncols=True)
            running = 0.0
            count = 0
            for batch in pbar:
                x, y, x_mark, idx = unpack_standard_batch(batch, self.use_timestamps, self.device)
                w = weights_t[idx.long()].to(self.device)
                optimizer.zero_grad(set_to_none=True)
                out_norm = model_forward(model, x, x_mark, y)
                out = self.train_set.denormalize(out_norm)
                per = F.smooth_l1_loss(out, y, reduction="none").mean(dim=(1, 2))
                loss = (per * w).sum() / (w.sum() + 1e-8)
                loss.backward()
                optimizer.step()
                running += float(loss.detach()) * x.shape[0]
                count += x.shape[0]
                pbar.set_postfix(loss=f"{running/max(count,1):.4f}")

            if ((epoch + 1) % self.cfg.eval_every == 0) or (epoch + 1 == self.cfg.final_epochs):
                metrics = self.evaluate(model)
                metrics["epoch"] = epoch + 1
                history.append(metrics)
                print(f"[FoRC] epoch={epoch+1} clean_MAE={metrics['clean_mae']:.6f} "
                      f"attack_MAE={metrics['attack_mae']:.6f}")

        torch.save(model.state_dict(), os.path.join(self.output_dir, "forc_final_model.pth"))
        with open(os.path.join(self.output_dir, "training_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        return model, history[-1]

    @torch.no_grad()
    def evaluate(self, model):
        model.eval()
        clean_loader = DataLoader(self.test_set, batch_size=self.cfg.score_batch_size, shuffle=False)
        attack_loader = DataLoader(self.poison_test_set, batch_size=self.cfg.score_batch_size, shuffle=False)

        clean_pred, clean_tgt = [], []
        for batch in clean_loader:
            x, y, x_mark, _ = unpack_standard_batch(batch, self.test_set.use_timestamps, self.device)
            out = self.test_set.denormalize(model_forward(model, x, x_mark, y))
            clean_pred.append(out.cpu().numpy())
            clean_tgt.append(y.cpu().numpy())
        clean_pred = np.concatenate(clean_pred, 0)
        clean_tgt = np.concatenate(clean_tgt, 0)
        clean_mae = mean_absolute_error(clean_tgt.reshape(-1), clean_pred.reshape(-1))

        atk_pred, atk_tgt = [], []
        for batch in attack_loader:
            x, y, x_mark, _ = unpack_standard_batch(batch, self.poison_test_set.use_timestamps, self.device)
            out = self.poison_test_set.denormalize(model_forward(model, x, x_mark, y))
            vars_ = self.poison_test_set.atk_vars
            plen = int(self.poison_test_set.pattern_len)
            out = out[:, :plen, vars_]
            y = y[:, :plen, vars_]
            atk_pred.append(out.cpu().numpy())
            atk_tgt.append(y.cpu().numpy())
        atk_pred = np.concatenate(atk_pred, 0)
        atk_tgt = np.concatenate(atk_tgt, 0)
        attack_mae = mean_absolute_error(atk_tgt.reshape(-1), atk_pred.reshape(-1))
        return {"clean_mae": float(clean_mae), "attack_mae": float(attack_mae)}


def oracle_debug_scores(default_cfg, cfg, result):
    """Optional analysis only. Never changes model weights or thresholds."""
    try:
        original_path = default_cfg["Dataset"][cfg.dataset]["data_filename"]
        if cfg.dataset.startswith("PEMS") and original_path.endswith(".npz"):
            clean_full = np.load(original_path)["data"][:, :, 0]
        else:
            import pandas as pd
            clean_full = pd.read_csv(original_path).values[:, 1:].astype(np.float32)
        clean_train = clean_full[:int(0.6 * len(clean_full))]

        poisoned_path = os.path.join(cfg.attack_save_folder, "poisoned_dataset.csv")
        import pandas as pd
        poisoned_full = pd.read_csv(poisoned_path).values[:, 1:].astype(np.float32)
        poisoned_train = poisoned_full[:int(0.6 * len(poisoned_full))]
        if clean_train.shape != poisoned_train.shape:
            print(f"[oracle_debug] shape mismatch clean={clean_train.shape} poison={poisoned_train.shape}; skip")
            return
        changed_t = np.any(np.abs(clean_train - poisoned_train) > 1e-6, axis=1)
        y = np.zeros(len(result["origin_score"]), dtype=np.int64)
        span = cfg.seq_len + cfg.pred_len
        for i in range(len(y)):
            y[i] = int(np.any(changed_t[i:i+span]))
        if y.min() == y.max():
            print("[oracle_debug] only one class in oracle window labels; skip AUC")
            return
        from sklearn.metrics import roc_auc_score, average_precision_score
        auc = roc_auc_score(y, result["origin_score"])
        ap = average_precision_score(y, result["origin_score"])
        info = {"oracle_window_positive_rate": float(y.mean()),
                "oracle_score_auroc": float(auc),
                "oracle_score_auprc": float(ap)}
        print("[oracle_debug]", json.dumps(info, indent=2))
        with open(os.path.join(cfg.output_dir, "oracle_debug.json"), "w") as f:
            json.dump(info, f, indent=2)
    except Exception as e:
        print("[oracle_debug] failed but defense continues:", repr(e))


def main():
    cfg, default_cfg = parse_args()
    if not os.path.isdir(cfg.attack_save_folder):
        raise FileNotFoundError(cfg.attack_save_folder)
    seed_torch(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    data_cfg = cfg.Dataset
    data_cfg.data_filename = os.path.join(cfg.attack_save_folder, "poisoned_dataset.csv")
    if not data_cfg.use_timestamps:
        mean, std, train_seq, test_seq = load_raw_data(data_cfg)
        train_stamps = test_stamps = None
    else:
        mean, std, train_seq, test_seq, train_stamps, test_stamps = load_raw_data(data_cfg)

    defender = FoRCDefender(cfg, mean, std, train_seq, test_seq, train_stamps, test_stamps, device)

    print("=== Stage 1: warm-up model learns the supplied (possibly poisoned) training set ===")
    warmup = defender.new_model()
    defender.train_plain(warmup, cfg.warmup_epochs, tag="warmup")
    warm_metrics = defender.evaluate(warmup)
    print("Warm-up metrics:", warm_metrics)
    torch.save(warmup.state_dict(), os.path.join(cfg.output_dir, "forc_warmup_model.pth"))

    print("=== Stage 2: Forecast-Origin Revision Concentration scoring ===")
    weights, result = defender.build_weights(warmup)
    if cfg.oracle_debug:
        oracle_debug_scores(default_cfg, cfg, result)

    print("=== Stage 3: weighted relearning from scratch ===")
    seed_torch(cfg.seed)
    final_model, final_metrics = defender.train_weighted(weights)
    report = {"warmup": warm_metrics, "final": final_metrics}
    with open(os.path.join(cfg.output_dir, "final_results.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("Final:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
