"""Prepare causal 250 ms books and chronological five-second direction labels."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data import Segment, WINDOW

GRID_US = 250_000
MAX_STALE_US = 2_000_000
LOOKAHEAD = 20
CAPTURE = {"pilot": (360, 120, 240), "full": (129600, 43200, 86400) }


def verified_chunks(path, seconds):
    """Read a fixed prefix and keep each collection session separate."""
    digest = hashlib.sha256()
    batches, times, books = [], [], []
    origin, previous, previous_session = None, None, None
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            timestamp, session, book = json.loads(line)
            if origin is None:
                origin = -(-timestamp // GRID_US) * GRID_US
            if timestamp >= origin + seconds * 1_000_000:
                break
            if previous is not None:
                if timestamp < previous:
                    raise ValueError("Capture timestamps went backwards")
                if session != previous_session or timestamp - previous > MAX_STALE_US:
                    batches.append((np.array(times, dtype=np.int64), np.array(books)))
                    times, books = [], []
            times.append(timestamp)
            books.append(book)
            digest.update(line)
            previous, previous_session = timestamp, session
        else:
            raise ValueError("Capture has not reached the requested duration")
    if previous is None or timestamp < origin + seconds * 1_000_000:
        raise ValueError("Capture has not reached the requested duration")
    if times:
        batches.append((np.array(times, dtype=np.int64), np.array(books)))
    return origin, batches, digest.hexdigest()


def sample_segment(times, books, start, stop):
    first = -(-max(start, times[0]) // GRID_US) * GRID_US
    last = min(stop - 1, times[-1])
    grid = np.arange(first, last + 1, GRID_US, dtype=np.int64)
    source = np.searchsorted(times, grid, side="right") - 1
    if np.any(grid - times[source] > MAX_STALE_US):
        raise ValueError("Input must be partitioned at stale gaps before sampling")
    return grid, books[source]


def validate_books(books):
    if (books.ndim != 2 or books.shape[1] != 40 or not np.isfinite(books).all()
            or (books <= 0).any() or (books[:, 0] <= books[:, 2]).any()
            or (np.diff(books[:, 0::4], axis=1) <= 0).any()
            or (np.diff(books[:, 2::4], axis=1) >= 0).any()):
        raise ValueError("Malformed L2 prices or sizes")


def prepare(path, output, durations):
    origin, chunks, digest = verified_chunks(path, sum(durations))
    edges = origin + np.cumsum((0, *durations), dtype=np.int64) * 1_000_000
    phases = [[], [], []]
    for i, (start, stop) in enumerate(zip(edges, edges[1:])):
        for times, book in chunks:
            if times[-1] < start or times[0] >= stop:
                continue
            grid, rows = sample_segment(times, book, start, stop)
            if len(grid) >= WINDOW + LOOKAHEAD:
                validate_books(rows)
                phases[i].append((grid, rows))
        if not phases[i]:
            raise ValueError(f"Phase {i} has no complete windows")
    arrays = {}
    for i, phase in enumerate(phases):
        for j, (grid, rows) in enumerate(phase):
            arrays[f"t_{i}_{j}"] = grid
            arrays[f"x_{i}_{j}"] = rows
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    metadata = {
        "venue": "Kraken", "symbol": "BTC/USD", "fee_bps": 80, "grid_ms": GRID_US // 1000,
        "lookahead_steps": LOOKAHEAD, "capture_prefix_sha256": digest,
        "split_utc": [datetime.fromtimestamp(int(t) / 1e6, timezone.utc).isoformat()
                      for t in edges],
        "durations_seconds": list(durations),
        "sampled_rows": [sum(len(t) for t, _ in phase) for phase in phases],
        "segments": [len(phase) for phase in phases],
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def mid(books):
    return (books[:, 0] + books[:, 2]) / 2


def crypto_splits(root):
    path = root if root.suffix == ".npz" else root / "crypto.npz"
    splits = [[], [], []]
    metadata = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as capture:
        half_spreads = []
        for j in range(metadata["segments"][0]):
            x = capture[f"x_0_{j}"]
            half_spreads.append((x[:, 0] - x[:, 2]) / (2 * mid(x)))
        band = float(np.median(np.concatenate(half_spreads)))
        for i, phase in enumerate(splits):
            for j in range(metadata["segments"][i]):
                t, raw = capture[f"t_{i}_{j}"], capture[f"x_{i}_{j}"]
                middle = mid(raw)
                move = middle[LOOKAHEAD:] / middle[:-LOOKAHEAD] - 1
                labels = np.full(len(raw), 1, dtype=np.int64)
                labels[:-LOOKAHEAD] = np.where(move > band, 0, np.where(move < -band, 2, 1))
                features = raw.copy()
                features[:, 0::2] = (features[:, 0::2] / middle[:, None] - 1) * 10_000
                features[:, 1::2] = np.log1p(features[:, 1::2])
                group = datetime.fromtimestamp(int(t[0]) / 1e6, timezone.utc).date().isoformat()
                phase.append(Segment(f"{i}/{j}", group, features.astype(np.float32), labels,
                                     LOOKAHEAD, raw, t))
    return splits, {**metadata, "flat_band_bps": band * 10_000}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--protocol", choices=CAPTURE, default="full")
    args = parser.parse_args()
    print(json.dumps(prepare(args.capture, args.output, CAPTURE[args.protocol]), indent=2))
