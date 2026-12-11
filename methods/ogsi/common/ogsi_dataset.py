from __future__ import annotations

from torch.utils.data import Dataset


class AdjacentOriginPairDataset(Dataset):
    """Return adjacent forecasting origins from an existing TimeGuard TimeDataset.

    Item k corresponds to current base index i=k+1 and previous base index i-1.
    The wrapper never changes input histories or labels.
    """

    def __init__(self, base_dataset):
        if len(base_dataset) < 2:
            raise ValueError("base dataset must contain at least two windows")
        self.base = base_dataset
        self.use_timestamps = base_dataset.use_timestamps

    def __len__(self):
        return len(self.base) - 1

    def __getitem__(self, k):
        i = int(k) + 1
        cur = self.base[i]
        prev = self.base[i - 1]
        return cur, prev
