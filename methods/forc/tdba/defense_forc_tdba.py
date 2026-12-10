"""FoRC defense adapter for steven705/TDBA.

Place this file and forc_core.py in TDBA/TDBA/. The script loads an attacker
checkpoint produced by the official TDBA code, materializes the official
poisoned training set in memory, then runs the same FoRC defense used for the
BackTime/TimeGuard experiment.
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
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import load_raw_data
from trainer import Trainer, MODEL_MAP
from forc_core import FoRCConfig, compute_forc_scores, save_diagnostics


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


def make_config(model_name, dataset, pattern_type, trigger_name, batch_size):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open("configs/train_config.yaml", "r"), Loader=yaml.FullLoader)["Train"]
    cfg["model_name"] = model_name
    cfg["dataset"] = dataset
    cfg["pattern_type"] = pattern_type
    cfg["trigger_name"] = trigger_name
    cfg["batch_size"] = batch_size
    cfg["Dataset"] = deepcopy(default["Dataset"][dataset])
    cfg["Target_Pattern"] = deepcopy(default["Target_Pattern"][pattern_type])
    cfg["Model"] = deepcopy(default["Model"][model_name])
    cfg["Surrogate"] = deepcopy(default["Model"][cfg["surrogate_name"]])
    for key in ["Model", "Surrogate"]:
        cfg[key]["c_out"] = cfg["Dataset"]["num_of_vertices"]
        cfg[key]["enc_in"] = cfg["Dataset"]["num_of_vertices"]
        cfg[key]["dec_in"] = cfg["Dataset"]["num_of_vertices"]
    return edict(cfg)


def unpack_train_batch(batch, use_timestamps, device):
    if not use_timestamps:
        x, y, clean_y, idx = batch
        x_mark = None
    else:
        x, y, clean_y, x_mark, y_mark, idx = batch
        x_mark = x_mark.to(device)
    x = x.squeeze(2).float().to(device).permute(0, 2, 1)
    y = y.float().to(device).permute(0, 2, 1)
    if x_mark is None:
        x_mark = torch.zeros(x.shape[0], x.shape[1], 4, device=device)
    return x, y, x_mark, idx


def forward_model(model, x, x_mark, y):
    return model(x, x_mark, torch.zeros_like(y), None)


class TDBAFoRC:
    def __init__(self, trainer, args, device):
        self.trainer = trainer
        self.args = args
        self.device = device
        self.cfg = trainer.config
        self.use_timestamps = trainer.use_timestamps
        self.output_dir = args.output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Materialize the official TDBA poisoned training sequence using the
        # loaded attacker. No oracle information is used by FoRC afterwards.
        trainer.attacker.eval()
        trainer.attacker.sparse_inject_batch()
        trainer.train_set = trainer.attacker.dataset
        self.train_set = trainer.train_set

    def new_model(self):
        return MODEL_MAP[self.cfg.model_name](deepcopy(self.cfg.Model)).to(self.device)

    def train_plain(self, model, epochs, tag):
        loader = DataLoader(self.train_set, batch_size=self.args.batch_size, shuffle=True)
        opt = optim.Adam(model.parameters(), lr=self.args.learning_rate)
        for ep in range(epochs):
            model.train()
            pbar = tqdm(loader, desc=f"{tag} {ep+1}/{epochs}", dynamic_ncols=True)
            running, count = 0.0, 0
            for batch in pbar:
                x, y, x_mark, _ = unpack_train_batch(batch, self.use_timestamps, self.device)
                opt.zero_grad(set_to_none=True)
                out_norm = forward_model(model, x, x_mark, y)
                out = self.train_set.denormalize(out_norm)
                loss = F.smooth_l1_loss(out, y)
                loss.backward()
                opt.step()
                running += float(loss.detach()) * x.shape[0]
                count += x.shape[0]
                pbar.set_postfix(loss=f"{running/max(count,1):.4f}")
        return model

    @torch.no_grad()
    def collect_predictions(self, model):
        loader = DataLoader(self.train_set, batch_size=self.args.score_batch_size, shuffle=False)
        model.eval()
        preds, ids = [], []
        for batch in tqdm(loader, desc="Collect rolling-origin forecasts", dynamic_ncols=True):
            x, y, x_mark, idx = unpack_train_batch(batch, self.use_timestamps, self.device)
            preds.append(forward_model(model, x, x_mark, y).float().cpu().numpy())
            ids.append(np.asarray(idx))
        preds = np.concatenate(preds, 0)
        ids = np.concatenate(ids, 0)
        return preds[np.argsort(ids)]

    def score(self, warmup):
        preds = self.collect_predictions(warmup)
        fc = FoRCConfig(
            group_size=self.args.group_size,
            mad_threshold=self.args.mad_threshold,
            temperature=self.args.temperature,
            min_weight=self.args.min_weight,
            spread_radius=self.args.spread_radius,
        )
        res = compute_forc_scores(preds, fc)
        summary = save_diagnostics(self.output_dir, res, fc,
                                   extra={"num_train_windows": len(self.train_set), "attack": "TDBA"})
        print(json.dumps(summary, indent=2))
        if self.args.oracle_debug:
            self.oracle_debug(res)
        return res["weights"], res

    def train_weighted(self, weights):
        model = self.new_model()
        loader = DataLoader(self.train_set, batch_size=self.args.batch_size, shuffle=True)
        opt = optim.Adam(model.parameters(), lr=self.args.learning_rate)
        wt = torch.from_numpy(weights).float()
        history = []
        for ep in range(self.args.final_epochs):
            model.train()
            pbar = tqdm(loader, desc=f"final {ep+1}/{self.args.final_epochs}", dynamic_ncols=True)
            running, count = 0.0, 0
            for batch in pbar:
                x, y, x_mark, idx = unpack_train_batch(batch, self.use_timestamps, self.device)
                w = wt[idx.long()].to(self.device)
                opt.zero_grad(set_to_none=True)
                out_norm = forward_model(model, x, x_mark, y)
                out = self.train_set.denormalize(out_norm)
                per = F.smooth_l1_loss(out, y, reduction="none").mean(dim=(1, 2))
                loss = (per * w).sum() / (w.sum() + 1e-8)
                loss.backward()
                opt.step()
                running += float(loss.detach()) * x.shape[0]
                count += x.shape[0]
                pbar.set_postfix(loss=f"{running/max(count,1):.4f}")
            if ((ep + 1) % self.args.eval_every == 0) or (ep + 1 == self.args.final_epochs):
                metrics = self.evaluate(model)
                metrics["epoch"] = ep + 1
                history.append(metrics)
                print(f"[FoRC-TDBA] epoch={ep+1} clean_MAE={metrics['clean_mae']:.6f} "
                      f"attack_MAE={metrics['attack_mae']:.6f}")
        torch.save(model.state_dict(), os.path.join(self.output_dir, "forc_final_model.pth"))
        with open(os.path.join(self.output_dir, "training_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        return model, history[-1]

    @torch.no_grad()
    def evaluate(self, model):
        model.eval()
        clean_loader = DataLoader(self.trainer.cln_test_set,
                                  batch_size=self.args.score_batch_size, shuffle=False)
        attack_loader = DataLoader(self.trainer.atk_test_set,
                                   batch_size=self.args.score_batch_size, shuffle=False,
                                   collate_fn=self.trainer.atk_test_set.collate_fn)

        cp, ct = [], []
        for batch in clean_loader:
            x, y, x_mark, _ = unpack_train_batch(batch, self.use_timestamps, self.device)
            out = self.trainer.cln_test_set.denormalize(forward_model(model, x, x_mark, y))
            cp.append(out.cpu().numpy())
            ct.append(y.cpu().numpy())
        cp, ct = np.concatenate(cp, 0), np.concatenate(ct, 0)
        clean_mae = mean_absolute_error(ct.reshape(-1), cp.reshape(-1))
        clean_rmse = mean_squared_error(ct.reshape(-1), cp.reshape(-1)) ** 0.5

        attacked_targets, attacked_preds = [], []
        for batch in attack_loader:
            if not self.use_timestamps:
                clean_x, x, y, clean_y, idx, delta = batch
                x_mark = None
            else:
                clean_x, x, y, clean_y, x_mark, y_mark, idx, delta = batch
                x_mark = x_mark.to(self.device)
            x = x.squeeze(2).float().to(self.device).permute(0, 2, 1)
            y = y.float().to(self.device).permute(0, 2, 1)
            if x_mark is None:
                x_mark = torch.zeros(x.shape[0], x.shape[1], 4, device=self.device)
            out = self.trainer.atk_test_set.denormalize(forward_model(model, x, x_mark, y))

            # Match the official TDBA evaluation: only the injected target
            # intervals for each attacked variable count toward attack MAE.
            for b in range(y.shape[0]):
                for j, var in enumerate(self.trainer.attacker.atk_vars.tolist()):
                    s = int(delta[b][j])
                    e = min(s + int(self.trainer.attacker.pattern_len), y.shape[1])
                    if s < e:
                        attacked_targets.append(y[b, s:e, var].detach().cpu().numpy())
                        attacked_preds.append(out[b, s:e, var].detach().cpu().numpy())
        at = np.concatenate([np.ravel(x) for x in attacked_targets])
        ap = np.concatenate([np.ravel(x) for x in attacked_preds])
        attack_mae = mean_absolute_error(at, ap)
        attack_rmse = mean_squared_error(at, ap) ** 0.5
        return {"clean_mae": float(clean_mae), "clean_rmse": float(clean_rmse),
                "attack_mae": float(attack_mae), "attack_rmse": float(attack_rmse)}

    def oracle_debug(self, result):
        try:
            clean = self.train_set.data.detach().cpu().numpy()
            poison = self.train_set.poisoned_data.detach().cpu().numpy()
            changed_t = np.any(np.abs(clean - poison) > 1e-6, axis=(0, 1))
            y = np.zeros(len(result["origin_score"]), dtype=np.int64)
            span = self.cfg.Model.seq_len + self.cfg.Model.pred_len
            for i in range(len(y)):
                y[i] = int(np.any(changed_t[i:i + span]))
            if y.min() == y.max():
                return
            from sklearn.metrics import roc_auc_score, average_precision_score
            info = {
                "oracle_window_positive_rate": float(y.mean()),
                "oracle_score_auroc": float(roc_auc_score(y, result["origin_score"])),
                "oracle_score_auprc": float(average_precision_score(y, result["origin_score"])),
            }
            print("[oracle_debug]", json.dumps(info, indent=2))
            with open(os.path.join(self.output_dir, "oracle_debug.json"), "w") as f:
                json.dump(info, f, indent=2)
        except Exception as e:
            print("[oracle_debug] failed but defense continues:", repr(e))


def build_official_trainer(cfg, trigger_name, device, attacker_state):
    dc = cfg.Dataset
    if not dc.use_timestamps:
        mean0, std0, train, test, val = load_raw_data(dc)
        train_stamps = test_stamps = val_stamps = None
    else:
        mean0, std0, train, test, val, train_stamps, test_stamps, val_stamps = load_raw_data(dc)

    scaler = StandardScaler()
    fit_x = train[:, :, 0] if train.ndim == 3 else train
    scaler.fit(fit_x)

    # Construct the official Trainer with the exact attacked-variable set and
    # target tensor stored by the checkpoint. TgrGCN uses atk_vars at init, so
    # this avoids any hidden mismatch before load_state_dict restores the rest.
    atk_vars = torch.as_tensor(attacker_state["atk_vars"], dtype=torch.long, device=device)
    mean = torch.tensor(scaler.mean_, dtype=torch.float32, device=device)
    std = torch.tensor(np.sqrt(scaler.var_), dtype=torch.float32, device=device)
    target = torch.as_tensor(attacker_state["target_pattern"], dtype=torch.float32, device=device)

    return Trainer(
        cfg, atk_vars, target, mean0, std0,
        std[atk_vars], mean[atk_vars],
        train, test, val,
        train_stamps, test_stamps, val_stamps,
        device,
        num_for_hist=cfg.Model.seq_len,
        num_for_futr=cfg.Model.pred_len,
        trigger_name=trigger_name,
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attacker_ckpt", required=True)
    p.add_argument("--model", default="Autoformer")
    p.add_argument("--dataset", default="PEMS03")
    p.add_argument("--pattern", default="cone")
    p.add_argument("--trigger", default="TgrGCN")
    p.add_argument("--gpu", default="0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output_dir", default="./forc_results/TDBA_PEMS03")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--score_batch_size", type=int, default=64)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=20)
    p.add_argument("--final_epochs", type=int, default=80)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--group_size", type=int, default=5)
    p.add_argument("--mad_threshold", type=float, default=3.5)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--min_weight", type=float, default=0.05)
    p.add_argument("--spread_radius", type=int, default=1)
    p.add_argument("--oracle_debug", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    seed_torch(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = make_config(args.model, args.dataset, args.pattern, args.trigger, args.batch_size)
    state = torch.load(args.attacker_ckpt, map_location=device)
    ckpt_trigger = state.get("trigger_name", args.trigger)
    trainer = build_official_trainer(cfg, ckpt_trigger, device, state)
    trainer.load_attacker(state)
    print("Loaded official TDBA attacker:", args.attacker_ckpt)
    defender = TDBAFoRC(trainer, args, device)

    warm = defender.new_model()
    defender.train_plain(warm, args.warmup_epochs, "warmup")
    warm_metrics = defender.evaluate(warm)
    print("Warm-up:", json.dumps(warm_metrics, indent=2))
    torch.save(warm.state_dict(), os.path.join(args.output_dir, "forc_warmup_model.pth"))

    weights, result = defender.score(warm)
    seed_torch(args.seed)
    final, final_metrics = defender.train_weighted(weights)
    report = {"warmup": warm_metrics, "final": final_metrics}
    with open(os.path.join(args.output_dir, "final_results.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
