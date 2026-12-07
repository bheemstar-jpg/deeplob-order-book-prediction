"""Replay long-only signals on held-out raw L2 books without overlapping positions."""
import argparse
from pathlib import Path

import numpy as np

from src.crypto import GRID_US, LOOKAHEAD, crypto_splits, mid
from src.train import atomic_json

SIZE = 0.01
THRESHOLDS = (0.0, 0.4, 0.55, 0.7, 0.85)


def fill(book, size, buy):
    prices = book[0::4] if buy else book[2::4]
    available = book[1::4] if buy else book[3::4]
    remaining = size - np.r_[0.0, np.cumsum(available[:-1])]
    amounts = np.minimum(np.maximum(remaining, 0), available)
    if amounts.sum() < size - 1e-10:
        return None
    return float(np.dot(amounts, prices) / size)


def replay(segments, groups, indices, signals, fee_bps, size=SIZE, delay=1):
    """Close after a fixed hold or at the next valid depth while in the segment."""
    trades = []
    rejected = dict(gap_or_end=0, entry_depth=0, unresolved_exit=0, delayed_exit=0)
    for group, segment in enumerate(segments):
        book, stamps = segment.books, segment.timestamps
        middle = mid(book)
        next_allowed = 0
        for signal in indices[(groups == group) & signals]:
            entry = int(signal) + delay
            if entry < next_allowed:
                continue
            target_exit = entry + LOOKAHEAD
            if target_exit >= len(book):
                rejected["gap_or_end"] += 1
                continue
            opened = fill(book[entry], size, buy=True)
            if opened is None:
                rejected["entry_depth"] += 1
                continue
            exit_at = target_exit
            closed = fill(book[exit_at], size, buy=False)
            while closed is None and exit_at + 1 < len(book):
                exit_at += 1
                closed = fill(book[exit_at], size, buy=False)
            if closed is None:
                rejected["unresolved_exit"] += 1
                break
            if exit_at > target_exit:
                rejected["delayed_exit"] += 1
            next_allowed = exit_at + 1
            base = middle[entry] / 10_000
            fee = fee_bps / 10_000 * (opened + closed)
            trades.append({
                "entry_us": int(stamps[entry]), "exit_us": int(stamps[exit_at]),
                "gross_bps": (middle[exit_at] - middle[entry]) / base,
                "spread_only_bps": (book[exit_at, 2] - book[entry, 0]) / base,
                "depth_only_bps": (closed - opened) / base,
                "net_bps": (closed - opened - fee) / base,
                "entry_spread_bps": (book[entry, 0] - book[entry, 2]) / base,
            })
    return trades, rejected


def summarize(trades, rejected, valid_seconds, spread_cut):
    out = {"trades": len(trades), "rejected": rejected}
    for field in ("gross_bps", "spread_only_bps", "depth_only_bps", "net_bps"):
        out[field] = float(np.mean([row[field] for row in trades])) if trades else None
    out["exposure_fraction"] = sum((r["exit_us"] - r["entry_us"]) / 1e6
                                   for r in trades) / valid_seconds
    out["profitable_fraction"] = (float(np.mean([r["net_bps"] > 0 for r in trades]))
                                  if trades else None)
    out["spread_regimes"] = {}
    for regime in ("tight", "wide"):
        rows = [t["net_bps"] for t in trades
                if (t["entry_spread_bps"] <= spread_cut) == (regime == "tight")]
        out["spread_regimes"][regime] = {"trades": len(rows),
                                        "net_bps": float(np.mean(rows)) if rows else None}
    return out


def run(path, results, output, seed):
    (_, val, test), metadata = crypto_splits(path)
    fee = metadata["fee_bps"]
    spread_cut = 2 * metadata["flat_band_bps"]
    valid_seconds = sum(len(seg.books) for seg in test) * GRID_US / 1e6
    strategies = {}
    reference = None
    for name in ("logreg", "deeplob"):
        with np.load(results / f"{name}_h10_s{seed}.npz") as pred:
            vg, vi, vprob = (pred[f"validation_{key}"]
                            for key in ("group", "local", "probabilities"))
            groups, indices, probs = (pred[key] for key in ("group", "local", "probabilities"))
        if reference is not None and not (
            np.array_equal(groups, reference[0]) and np.array_equal(indices, reference[1])
        ):
            raise ValueError("Execution comparisons require identical scored test windows")
        reference = groups, indices
        candidates = []
        for threshold in THRESHOLDS:
            trades, _ = replay(val, vg, vi, (vprob.argmax(1) == 0) &
                               (vprob[:, 0] >= threshold), fee_bps=0)
            if len(trades) >= 5:
                candidates.append((float(np.mean([r["depth_only_bps"] for r in trades])),
                                   -threshold))
        threshold = -max(candidates)[1] if candidates else 0.0
        strategies[name] = (groups, indices, (probs.argmax(1) == 0) & (probs[:, 0] >= threshold),
                            threshold)
    groups, indices = reference
    # A signal every 10 seconds on the evaluation grid, with a time-only phase.
    _, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    fixed = (indices - indices[first][inverse]) % 40 == 0
    strategies["fixed_interval"] = (groups, indices, fixed, None)
    strategies["no_trade"] = (groups, indices, np.zeros(len(groups), dtype=bool), None)
    payload = {"metadata": metadata, "base_fee_bps": fee, "size_btc": SIZE,
               "spread_cut_bps": spread_cut, "strategies": {}}
    for name, (groups, indices, signals, threshold) in strategies.items():
        scenarios = {}
        for scenario, rate, size, delay in (
            ("base", fee, SIZE, 1), ("delay_1s", fee, SIZE, 4),
            ("size_10x", fee, SIZE * 10, 1), ("lower_fee", fee / 4, SIZE, 1),
            ("no_fee", 0, SIZE, 1),
        ):
            rows, violations = replay(test, groups, indices, signals, rate, size, delay)
            scenarios[scenario] = summarize(rows, violations, valid_seconds, spread_cut)
        payload["strategies"][name] = {"threshold": threshold, "scenarios": scenarios}
    atomic_json(output, payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.results, args.results / "replay.json", args.seed)
