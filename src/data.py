"""FI-2010 loading with strictly chronological splits (no shuffling, no leakage).

File layout (DecPre/Zscore/MinMax variants share it): a (149, N) text matrix.
  rows 0-39   : 10 levels x [ask_price, ask_vol, bid_price, bid_vol]
  rows 40-143 : hand-crafted features (unused here)
  rows 144-148: labels for horizons k = 1, 2, 3, 5, 10 events; 1=up, 2=flat, 3=down
"""
import numpy as np
import torch
from torch.utils.data import Dataset

HORIZONS = [1, 2, 3, 5, 10]
WINDOW = 100


def load_fi2010(path, horizon=10):
    """Return raw features (N, 40) and labels (N,) in {0:up, 1:flat, 2:down}."""
    raw = np.loadtxt(path)
    feats = raw[:40, :].T.astype(np.float32)
    labels = raw[144 + HORIZONS.index(horizon), :].astype(np.int64) - 1
    return feats, labels


def chrono_split(n, val_frac=0.2):
    """Index boundary: first (1-val_frac) is train, the rest is validation."""
    return int(n * (1 - val_frac))


def fit_zscore(train_feats):
    return train_feats.mean(0), train_feats.std(0) + 1e-8


class WindowDataset(Dataset):
    """Sample i = events [i-T+1 .. i], label at event i. Windows never cross splits."""

    def __init__(self, feats, labels, mean, std, window=WINDOW, flat=False):
        self.x = torch.from_numpy((feats - mean) / std)
        self.y = torch.from_numpy(labels)
        self.window, self.flat = window, flat

    def __len__(self):
        return len(self.y) - self.window + 1

    def __getitem__(self, i):
        x = self.x[i:i + self.window]          # (T, 40)
        y = self.y[i + self.window - 1]
        return (x.reshape(-1) if self.flat else x), y

    def label_index(self, i):
        return i + self.window - 1
