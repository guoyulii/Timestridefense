from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


@dataclass
class FIREv2GateConfig:
    init_beta: float = 4.0
    init_w_z: float = 0.25
    init_w_a: float = 0.50
    init_w_za: float = 0.10
    gate_floor: float = 0.0
    gate_ceiling: float = 1.0


class MonotoneObservationGate(nn.Module):
    """Shared monotone channel gate.

    g(z,a) = floor + (ceiling-floor) * sigmoid(beta
             - softplus(wz) relu(z)
             - softplus(wa) relu(a)
             - softplus(wza) relu(z) relu(a))

    The same small gate is shared across all channels and datasets. Channel specificity
    comes from channel-resolved FIRE scores rather than learned channel IDs.
    """

    def __init__(self, cfg: FIREv2GateConfig):
        super().__init__()
        self.cfg = cfg
        self.beta = nn.Parameter(torch.tensor(float(cfg.init_beta)))
        self.raw_w_z = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(cfg.init_w_z)).clamp_min(1e-4))))
        self.raw_w_a = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(cfg.init_w_a)).clamp_min(1e-4))))
        self.raw_w_za = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(cfg.init_w_za)).clamp_min(1e-4))))

    def positive_weights(self) -> Dict[str, torch.Tensor]:
        return {
            "w_z": F.softplus(self.raw_w_z),
            "w_a": F.softplus(self.raw_w_a),
            "w_za": F.softplus(self.raw_w_za),
        }

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        z_pos = F.relu(z)
        a_pos = F.relu(a)
        ws = self.positive_weights()
        logits = (
            self.beta
            - ws["w_z"] * z_pos
            - ws["w_a"] * a_pos
            - ws["w_za"] * z_pos * a_pos
        )
        g = torch.sigmoid(logits)
        lo = float(self.cfg.gate_floor)
        hi = float(self.cfg.gate_ceiling)
        return lo + (hi - lo) * g

    def export(self) -> Dict[str, float]:
        ws = self.positive_weights()
        return {
            "beta": float(self.beta.detach().cpu()),
            "w_z": float(ws["w_z"].detach().cpu()),
            "w_a": float(ws["w_a"].detach().cpu()),
            "w_za": float(ws["w_za"].detach().cpu()),
            "gate_floor": float(self.cfg.gate_floor),
            "gate_ceiling": float(self.cfg.gate_ceiling),
        }


def origin_self_contrast(z: np.ndarray) -> np.ndarray:
    """Causal within-sweep self contrast.

    Parameters
    ----------
    z : [B,K,C]
        Channel-resolved excess score from earliest -> latest transition.

    Returns
    -------
    a : [B,K,C]
        a[:,j,c] = z[:,j,c] - median(z[:,:j,c]). The first transition gets 0.
    """
    z = np.asarray(z, dtype=np.float32)
    if z.ndim != 3:
        raise ValueError("z must be [B,K,C]")
    a = np.zeros_like(z, dtype=np.float32)
    for j in range(1, z.shape[1]):
        baseline = np.median(z[:, :j, :], axis=1)
        a[:, j, :] = z[:, j, :] - baseline
    return a


def origin_self_contrast_torch(z: torch.Tensor) -> torch.Tensor:
    if z.ndim != 3:
        raise ValueError("z must be [B,K,C]")
    out = torch.zeros_like(z)
    for j in range(1, z.shape[1]):
        baseline = torch.median(z[:, :j, :], dim=1).values
        out[:, j, :] = z[:, j, :] - baseline
    return out


def robust_trimmed_mean(values: torch.Tensor, trim_fraction: float) -> torch.Tensor:
    """Mean after dropping the largest per-sample losses.

    This is used only during gate learning to reduce sensitivity to the small contaminated
    fraction of the poisoned training stream. No attack labels are used.
    """
    if values.ndim != 1:
        raise ValueError("values must be a vector of per-sample losses")
    if not (0.0 <= trim_fraction < 0.5):
        raise ValueError("trim_fraction must be in [0,0.5)")
    if len(values) == 0:
        return values.sum()
    keep = max(1, int(round(len(values) * (1.0 - trim_fraction))))
    return torch.topk(values, k=keep, largest=False).values.mean()


def gate_distribution(g: np.ndarray) -> Dict[str, float]:
    x = np.asarray(g, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    return {
        "mean": float(np.mean(x)),
        "q01": float(np.quantile(x, 0.01)),
        "q05": float(np.quantile(x, 0.05)),
        "q10": float(np.quantile(x, 0.10)),
        "q25": float(np.quantile(x, 0.25)),
        "q50": float(np.quantile(x, 0.50)),
        "min": float(np.min(x)),
        "frac_lt_0.95": float(np.mean(x < 0.95)),
        "frac_lt_0.75": float(np.mean(x < 0.75)),
        "frac_lt_0.50": float(np.mean(x < 0.50)),
        "frac_lt_0.25": float(np.mean(x < 0.25)),
    }


def save_gate_checkpoint(path: str | Path, gate: MonotoneObservationGate, extra: Optional[dict] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": gate.state_dict(),
        "config": asdict(gate.cfg),
        "learned": gate.export(),
        "extra": extra or {},
    }
    torch.save(payload, p)


def load_gate_checkpoint(path: str | Path, device: torch.device) -> Tuple[MonotoneObservationGate, dict]:
    payload = torch.load(path, map_location=device)
    cfg = FIREv2GateConfig(**payload["config"])
    gate = MonotoneObservationGate(cfg).to(device)
    gate.load_state_dict(payload["state_dict"])
    gate.eval()
    return gate, payload


def write_json(path: str | Path, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)
