"""Segmented FI-2010 and crypto datasets with end-of-window targets."""
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

WINDOW = 100
HORIZONS = (10, 20, 30, 50, 100)
CLASSES = ("up", "flat", "down")

# Decimal-precision stock/day counts verified by the linked boundary audit.
COUNTS = (
    (3454, 6318, 4922, 10719, 14099),
    (5079, 6122, 5965, 6712, 14519),
    (3903, 5411, 4027, 5186, 10008),
    (2806, 6992, 5342, 10819, 11064),
    (3030, 6728, 5946, 6378, 12703),
    (2263, 6243, 5607, 7007, 18032),
    (2801, 7060, 6740, 7854, 12891),
    (2647, 8662, 8591, 13229, 22349),
    (1873, 9271, 10036, 12880, 18112),
    (1888, 5128, 5722, 5821, 13378),
)


@dataclass
class Segment:
    name: str
    group: str
    features: np.ndarray
    labels: np.ndarray
    lookahead: int
    books: np.ndarray | None = None
    timestamps: np.ndarray | None = None


def load_fi2010(path, horizon):
    """Load only the 40 book features and selected label row."""
    label_row = 144 + HORIZONS.index(horizon)
    with Path(path).open() as source:
        features = np.array([np.fromstring(line, sep=" ", dtype=np.float32)
                             for line in islice(source, 40)]).T.copy()
        labels = np.fromstring(next(islice(source, label_row - 40, None)),
                               sep=" ", dtype=np.float32)
    if len(features) != len(labels) or not np.isfinite(features).all():
        raise ValueError(f"Malformed feature matrix: {path}")
    if not np.isin(labels, (1, 2, 3)).all():
        raise ValueError(f"Invalid FI-2010 target codes: {path}")
    return features, labels.astype(np.int64) - 1


def fi2010_splits(root, horizon, variant="DecPre", smoke=False):
    splits = [[], [], []]
    lookahead = horizon // 10

    def distribute(path, days):
        features, labels = load_fi2010(path, horizon)
        offset = 0
        for stock in range(5):
            for day in days:
                end = offset + COUNTS[day - 1][stock]
                group = f"day-{day:02d}"
                phase = 0 if day <= 6 else 1 if day == 7 else 2
                splits[phase].append(Segment(
                    f"{group}/stock-{stock + 1}", group,
                    features[offset:end], labels[offset:end], lookahead))
                offset = end
        if offset != len(labels):
            raise ValueError(f"Expected {offset} observations in {path}, got {len(labels)}")

    if smoke:
        for phase, name in enumerate(("train", "validation", "test")):
            x, y = load_fi2010(root / f"synthetic_{name}.txt", horizon)
            splits[phase].append(Segment(name, name, x, y, lookahead))
    else:
        distribute(root / f"Train_Dst_NoAuction_{variant}_CF_7.txt", range(1, 8))
        for day in range(8, 11):
            distribute(root / f"Test_Dst_NoAuction_{variant}_CF_{day - 1}.txt", (day,))
    return splits


def fit_zscore(segments):
    rows = np.concatenate([segment.features for segment in segments])
    return rows.mean(axis=0, dtype=np.float64).astype(np.float32), np.maximum(
        rows.std(axis=0, dtype=np.float64).astype(np.float32), 1e-8)


class WindowDataset(Dataset):
    """Store one copy of each book and gather windows from their valid end indices."""

    def __init__(self, segments, stats, stride=1, window=WINDOW):
        self.segments = segments
        self.window = window
        ends, groups, local = [], [], []
        offset = 0
        for group, segment in enumerate(segments):
            stop = len(segment.labels) - segment.lookahead
            indices = np.arange(window - 1, stop, stride, dtype=np.int64)
            ends.append(offset + indices)
            groups.append(np.full(len(indices), group, dtype=np.int32))
            local.append(indices)
            offset += len(segment.labels)
        mean, std = stats
        self.features = torch.from_numpy(
            (np.concatenate([s.features for s in segments]) - mean) / std)
        self.labels = torch.from_numpy(np.concatenate([s.labels for s in segments]))
        self.ends = torch.from_numpy(np.concatenate(ends))
        self.group = np.concatenate(groups)
        self.local = np.concatenate(local)
        self.offsets = torch.arange(1 - window, 1)

    def __len__(self):
        return len(self.ends)

    def batch(self, rows):
        ends = self.ends[rows]
        return self.features[ends[..., None] + self.offsets], self.labels[ends]

    def __getitem__(self, index):
        return self.batch(index)

    @property
    def targets(self):
        return self.labels[self.ends].numpy()
