"""Train one FEDformer on the received PEMS03 training split."""

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import smooth_l1_loss
from methods.recurrence.detector import detect
from methods.recurrence.reliability import lag_weights, reliability
from tools.recurrence_fed import BASE, CHECKPOINT, L, Fed


def train():
    np.random.seed(1)
    torch.manual_seed(1)
    frame = pd.read_csv(BASE / "poisoned_dataset.csv")
    x = frame.iloc[: int(0.6 * len(frame)), 1:].to_numpy(np.float32)
    mask = torch.from_numpy(detect(x, L))
    weights = lag_weights(torch.from_numpy(x), mask, L, L)
    net = Fed(x.shape[1]).cuda()
    mean, std = float(x.mean()), float(x.std())
    z = torch.as_tensor((x - mean) / std, device="cuda").unfold(0, 2 * L, 1)
    keep = reliability(mask.cuda(), weights.cuda())
    opt = torch.optim.Adam(net.parameters(), lr=0.0001)
    for epoch in range(1, 21):
        for ids in torch.randperm(len(z), device="cuda").split(512):
            w, k = z[ids], keep[ids]
            pred = net(w[:, :, :L])
            err = smooth_l1_loss(pred * std, w[:, :, L:] * std, reduction="none")
            loss = (err * k).sum() / k.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        print(f"Epoch {epoch}/20, last batch loss {loss.item():.4f}", flush=True)
    CHECKPOINT.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        dict(
            weights=net.state_dict(),
            mean=mean,
            std=std,
            epochs=20,
            seed=1,
            arm="lag",
            model="fed",
            lag_weights=weights,
        ),
        CHECKPOINT,
    )


if __name__ == "__main__":
    train()
