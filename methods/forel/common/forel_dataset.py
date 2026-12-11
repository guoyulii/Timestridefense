from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class RelabeledTimeDataset(Dataset):
    """Window-level relabeling wrapper that never rewrites the raw chronology.

    Inputs are returned exactly as stored in the poisoned base dataset.
    Only this window's supervision target is modified.

    correction_mask/value: [N,H,S]
    channel_ids: [S]
    """

    def __init__(self, base_dataset, channel_ids, correction_mask, correction_value):
        self.base = base_dataset
        self.channel_ids = np.asarray(channel_ids, dtype=np.int64)
        self.mask = np.asarray(correction_mask, dtype=np.uint8)
        self.value = np.asarray(correction_value, dtype=np.float32)
        if self.mask.shape != self.value.shape:
            raise ValueError("correction mask/value shape mismatch")
        if self.mask.shape[0] != len(base_dataset):
            raise ValueError("correction bank length mismatch")
        if self.mask.shape[2] != len(self.channel_ids):
            raise ValueError("correction channel count mismatch")

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        if name in {"base", "channel_ids", "mask", "value"}:
            raise AttributeError(name)
        return getattr(self.base, name)

    def _correct(self, target: torch.Tensor, idx: int) -> torch.Tensor:
        corrected = target.clone()
        ids = torch.from_numpy(self.channel_ids)
        m = torch.from_numpy(self.mask[idx].T.astype(bool))
        v = torch.from_numpy(self.value[idx].T).to(corrected.dtype)
        sub = corrected[ids]
        sub[m] = v[m]
        corrected[ids] = sub
        return corrected

    def __getitem__(self, idx):
        item = self.base[idx]
        if not self.base.use_timestamps:
            enc, target, clean_target, original_idx = item
            return enc, self._correct(target, idx), clean_target, original_idx
        enc, target, clean_target, x_mark, y_mark, original_idx = item
        return (
            enc,
            self._correct(target, idx),
            clean_target,
            x_mark,
            y_mark,
            original_idx,
        )
