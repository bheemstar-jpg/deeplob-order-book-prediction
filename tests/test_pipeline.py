import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src.bybit import Side, day_book
from src.costs import fill, replay
from src.crypto import GRID_US, sample_segment
from src.data import Segment, WindowDataset, fi2010_splits, fit_zscore
from src.synthetic import make
from src.train import report


def fixture(n=100, ask=101., bid=99.):
    depth = [(ask + level, .005, bid - level, .005) for level in range(10)]
    return np.tile(np.asarray(depth).reshape(1, 40), (n, 1))


class PipelineTest(unittest.TestCase):
    def test_windows_are_bounded_and_targets_align_to_final_book(self):
        a = Segment("a", "day-1", np.ones((7, 40), dtype=np.float32),
                    np.arange(7), 2)
        b = Segment("b", "day-2", np.full((7, 40), 2, dtype=np.float32),
                    np.arange(7), 2)
        ds = WindowDataset([a, b], fit_zscore([a]), window=3)
        self.assertEqual(ds.local.tolist(), [2, 3, 4, 2, 3, 4])
        self.assertEqual(ds.targets.tolist(), [2, 3, 4, 2, 3, 4])
        self.assertTrue((ds[2][0] == 0).all())
        self.assertTrue((ds[3][0] == 1e8).all())

    def test_synthetic_splits_have_distinct_sources(self):
        with tempfile.TemporaryDirectory() as root:
            for i, phase in enumerate(("train", "validation", "test")):
                make(Path(root) / f"synthetic_{phase}.txt", n=140, seed=i)
            train, val, test = fi2010_splits(Path(root), 10, smoke=True)
        x = [s[0].features for s in (train, val, test)]
        self.assertFalse(np.array_equal(x[0], x[1]))
        self.assertFalse(np.array_equal(x[1], x[2]))
        result = report(np.array([1, 1]), np.array([1, 1]))
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertEqual(np.array(result["confusion"]).shape, (3, 3))

    def test_asof_grid_never_reads_future(self):
        times = np.array([1, 200_000, 590_000])
        x = fixture(3)
        x[:, 0] += np.arange(3)
        grid, sampled = sample_segment(times, x, 0, 750_000)
        self.assertEqual(grid.tolist(), [250_000, 500_000])
        self.assertEqual(sampled[:, 0].tolist(), [102, 102])

    def test_bybit_level_updates_are_sorted_and_zero_deletes(self):
        bids = Side(-1)
        bids.apply([("99", "1"), ("102", "3"), ("101", "2")])
        bids.apply([("102", "0"), ("101", "7")])
        self.assertEqual(bids.best(), [(101., 7.), (99., 1.)])

    def test_archive_requires_a_new_snapshot_after_a_sequence_gap(self):
        messages = []
        for i in range(270):
            full = i in (0, 140)
            asks = [[str(101 + level), "1"] for level in range(10)] if full else []
            bids = [[str(99 - level), "1"] for level in range(10)] if full else []
            messages.append(json.dumps({
                "ts": i * 250, "type": "snapshot" if full else "delta",
                "data": {"s": "BTCUSDT", "a": asks, "b": bids,
                         "u": i + (2 if i >= 125 else 1)},
            }))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "depth.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("test.data", "\n".join(messages))
            chunks, quality = day_book(path, 0)
        self.assertEqual(quality["sequence_gaps"], 1)
        self.assertEqual([len(t) for t, _ in chunks], [125, 130])
        self.assertEqual(chunks[1][0][0], 140 * GRID_US)

    def test_replay_depth_fee_delay_and_nonoverlap(self):
        book = fixture()
        stamps = GRID_US * np.arange(len(book))
        segment = Segment("test", "day", book, np.zeros(len(book)), 20, book, stamps)
        self.assertAlmostEqual(fill(book[0], .01, buy=True), 101.5)
        self.assertAlmostEqual(fill(book[0], .01, buy=False), 98.5)
        self.assertIsNone(fill(book[0], .1, buy=True))
        groups, signals, indices = np.array([0, 0]), np.array([True, True]), np.array([0, 1])
        trades, rejects = replay([segment], groups, indices, signals, fee_bps=10, delay=4)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["entry_us"], 1_000_000)
        self.assertEqual(trades[0]["exit_us"], 6_000_000)
        self.assertAlmostEqual(trades[0]["spread_only_bps"], -200)
        self.assertAlmostEqual(trades[0]["net_bps"], -320)
        self.assertEqual(sum(rejects.values()), 0)
        self.assertEqual(replay([segment], groups, indices, signals, 10, size=.1)[1]["entry_depth"], 2)
        book[24:26, 3::4] = 0
        trades, rejects = replay([segment], groups, indices, signals, 10, delay=4)
        self.assertEqual(trades[0]["exit_us"], 6_500_000)
        self.assertEqual(rejects["delayed_exit"], 1)


if __name__ == "__main__":
    unittest.main()
