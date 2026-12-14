"""Writes a tiny FI-2010-shaped file so the pipeline can be smoke-tested offline.
NOT real data; never report results from it."""
from pathlib import Path
import numpy as np


def make(path, n=450, seed=0):
    rng = np.random.default_rng(seed)
    mid = 100 + np.cumsum(rng.normal(0, 0.01, n))
    x = np.zeros((149, n))
    for lvl in range(10):
        x[4 * lvl] = mid + 0.01 * (lvl + 1)       # ask price
        x[4 * lvl + 1] = rng.uniform(1, 10, n)
        x[4 * lvl + 2] = mid - 0.01 * (lvl + 1)   # bid price
        x[4 * lvl + 3] = rng.uniform(1, 10, n)
    for j, k in enumerate([1, 2, 3, 5, 10]):
        fwd = np.r_[mid[k:], np.full(k, mid[-1])] - mid
        x[144 + j] = np.where(fwd > 0.005, 1, np.where(fwd < -0.005, 3, 2))
    np.savetxt(path, x, fmt="%.5f")


if __name__ == "__main__":
    root = Path("data")
    root.mkdir(exist_ok=True)
    for seed, name in enumerate(("train", "validation", "test")):
        make(root / f"synthetic_{name}.txt", seed=seed)
