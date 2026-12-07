"""Rebuild and sample Bybit's public BTCUSDT spot depth archives."""
import argparse
import hashlib
import json
from bisect import bisect_left, insort
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src.crypto import GRID_US, LOOKAHEAD, MAX_STALE_US, validate_books
from src.data import WINDOW

DEPTH = 200
START = datetime(2026, 11, 27, tzinfo=timezone.utc)
DAYS = 7
ARCHIVE_BASE = "https://quote-saver.bycsi.com/orderbook/spot/BTCUSDT"


class Side:
    """Maintain price order while updating only levels touched by the feed."""

    def __init__(self, sign):
        self.sign = sign
        self.prices = []
        self.sizes = {}

    def apply(self, updates):
        for price, quantity in updates:
            key, size = self.sign * float(price), float(quantity)
            if size:
                if key not in self.sizes:
                    insort(self.prices, key)
                self.sizes[key] = size
            elif key in self.sizes:
                del self.sizes[key]
                self.prices.pop(bisect_left(self.prices, key))
        for key in self.prices[DEPTH:]:
            del self.sizes[key]
        del self.prices[DEPTH:]

    def best(self):
        return [(key * self.sign, self.sizes[key]) for key in self.prices[:10]]


def day_book(path, start):
    stop = start + 86_400_000_000
    rows, chunks = [], []
    previous_time = None
    update_id = None
    next_grid = start
    needs_state = True
    previous_book = None
    message_count, sequence_gaps, clock_reversals = 0, 0, 0

    def segment_end():
        if len(rows) >= WINDOW + LOOKAHEAD:
            timestamps, books = zip(*rows)
            matrix = np.asarray(books, dtype=np.float64)
            validate_books(matrix)
            chunks.append((np.asarray(timestamps, dtype=np.int64), matrix))
        rows.clear()

    def sample_to(end):
        nonlocal next_grid
        if previous_book is not None:
            while next_grid < end and next_grid - previous_time <= MAX_STALE_US:
                rows.append((next_grid, previous_book))
                next_grid += GRID_US

    with ZipFile(path) as archive:
        entries = [entry for entry in archive.namelist() if entry.endswith(".data")]
        if len(entries) != 1:
            raise ValueError(f"Expected one feed file in {path}")
        with archive.open(entries[0]) as stream:
            for line in stream:
                message = json.loads(line)
                timestamp = int(message["ts"]) * 1000
                if timestamp < start or timestamp >= stop:
                    continue
                data = message["data"]
                if data["s"] != "BTCUSDT":
                    raise ValueError(f"Unexpected instrument in {path}")
                message_count += 1
                if previous_time is not None and timestamp < previous_time:
                    # Keep archive arrival order and prevent backward grid movement.
                    timestamp = previous_time
                    clock_reversals += 1
                sample_to(timestamp)
                snapshot = message["type"] == "snapshot"
                stale = previous_time is None or timestamp - previous_time > MAX_STALE_US
                if snapshot:
                    bids, asks = Side(-1), Side(1)
                    needs_state = False
                elif needs_state:
                    previous_time = timestamp
                    continue
                elif data["u"] == update_id:
                    continue
                elif data["u"] != update_id + 1:
                    needs_state = True
                    previous_book = None
                    segment_end()
                    sequence_gaps += 1
                    previous_time = timestamp
                    continue
                if snapshot or stale:
                    segment_end()
                    next_grid = -(-timestamp // GRID_US) * GRID_US
                bids.apply(data["b"])
                asks.apply(data["a"])
                a, b = asks.best(), bids.best()
                if len(a) == len(b) == 10 and a[0][0] > b[0][0]:
                    previous_book = [value for ask, bid in zip(a, b)
                                     for value in (*ask, *bid)]
                    if not rows:
                        next_grid = max(next_grid, -(-timestamp // GRID_US) * GRID_US)
                else:
                    previous_book = None
                    segment_end()
                update_id, previous_time = data["u"], timestamp
    if previous_time is not None:
        sample_to(min(stop, previous_time + 1))
    segment_end()
    return chunks, {"messages": message_count, "sequence_gaps": sequence_gaps,
                    "clock_reversals": clock_reversals,
                    "sampled_rows": sum(len(t) for t, _ in chunks)}


def prepare(archives, output):
    arrays = {}
    manifest = {
        "venue": "Bybit", "symbol": "BTC/USDT", "fee_bps": 10,
        "grid_ms": GRID_US // 1000, "lookahead_steps": LOOKAHEAD,
        "split_utc": [(START + timedelta(days=d)).isoformat() for d in (0, 4, 5, 7)],
        "durations_seconds": [345600, 86400, 172800],
        "sampled_rows": [0, 0, 0], "segments": [0, 0, 0], "archives": {},
    }
    for day in range(DAYS):
        start = START + timedelta(days=day)
        date = start.date().isoformat()
        path = archives / f"cmpe401-bybit-{date}.zip"
        chunks, quality = day_book(path, int(start.timestamp()) * 1_000_000)
        if quality["sampled_rows"] < 0.90 * 86400 * 1_000_000 / GRID_US:
            raise ValueError(f"Less than 90% usable coverage on {date}: {quality}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        url = f"{ARCHIVE_BASE}/{date}_BTCUSDT_ob200.data.zip"
        manifest["archives"][date] = {"url": url, "sha256": digest, **quality}
        phase = 0 if day < 4 else 1 if day == 4 else 2
        for timestamps, books in chunks:
            segment = manifest["segments"][phase]
            arrays[f"t_{phase}_{segment}"] = timestamps
            arrays[f"x_{phase}_{segment}"] = books
            manifest["segments"][phase] += 1
        manifest["sampled_rows"][phase] += quality["sampled_rows"]
        print(date, quality, flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archives, args.output)
