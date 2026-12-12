"""Evaluate the final checkpoint on paired untriggered and triggered inputs."""

import json
import numpy as np
import torch
from tools.recurrence_fed import BASE, CHECKPOINT, L, Fed


@torch.no_grad()
def evaluate():
    np.random.seed(1)
    torch.manual_seed(1)
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if ck["arm"] != "lag" or ck["model"] != "fed" or ck["seed"] != 1:
        raise ValueError("Expected the seed-1 temporal dependency checkpoint")
    data = torch.load(
        BASE / "test_attacked_data.pth", map_location="cpu", weights_only=True
    )
    y = data["clean_targets"]
    net = Fed(y.shape[1])
    net.load_state_dict(ck["weights"])
    net.cuda().eval()

    def predict(x):
        return torch.cat(
            [
                (
                    net((batch.cuda() - ck["mean"]) / ck["std"]) * ck["std"]
                    + ck["mean"]
                ).cpu()
                for batch in x.split(256)
            ]
        )

    clean = predict(data["original_features"][:, :, 0, :])
    triggered = predict(data["features"][:, :, 0, :])
    channels = data["atk_vars"].long()
    h = int(data["pattern_len"])
    if not 0 < h <= L:
        raise ValueError("Invalid target horizon")

    def error(reference):
        return (triggered[:, channels, :h] - reference[:, channels, :h]).abs().mean(-1)

    attack = error(data["targets"])
    true = error(y)
    return dict(
        MAE_C=float((clean - y).abs().mean()),
        MAE_A=float(attack.mean()),
        ASR=float((attack < true).double().mean()),
        triggered_true=float(true.mean()),
    )


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
