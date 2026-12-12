"""Load the existing TimeGuard forecasting architecture for training and evaluation."""

from types import SimpleNamespace
import torch
from torch import nn
import yaml
from pathlib import Path

L = 12
BASE = Path("../TimeGuard/checkpoints/PEMS03_backtime_FEDformer_1212")
CHECKPOINT = Path("data/recurrence/fed_1_lag.pt")


class Fed(nn.Module):
    def __init__(self, channels):
        super().__init__()
        from forecast_models.FEDformer import Model

        with open("../TimeGuard/configs/default_config.yaml") as f:
            cfg = yaml.safe_load(f)["Model"]["FEDformer"]
        cfg.update(
            enc_in=channels,
            dec_in=channels,
            c_out=channels,
            token_len=L,
            seq_len=L,
            label_len=0,
            pred_len=L,
        )
        self.model = Model(SimpleNamespace(**cfg))

    def forward(self, x):
        x = x.transpose(1, 2)
        mark = x.new_zeros((len(x), L, 4))
        return self.model(x, mark, torch.zeros_like(x), None).transpose(1, 2)
