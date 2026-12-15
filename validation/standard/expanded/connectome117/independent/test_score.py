"""Unit tests for the independent-tractogram scorer, without any imaging data."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from score import edge_scores, medians, score, timing


def matrix(*edges):
    values = np.zeros((84, 84))
    for i, j, value in edges:
        values[i, j] = values[j, i] = value
    return values


class TestScore(unittest.TestCase):
    def test_edge_populations_and_self_connections(self):
        x = matrix((0, 0, 12), (1, 2, 8), (1, 3, 4))
        y = matrix((0, 0, 2), (1, 2, 5), (2, 3, 16))
        result = edge_scores({"count": x}, {"count": y}, "count")
        self.assertEqual(result["all_offdiag"]["n"], 3486)
        self.assertEqual(result["nonzero_union"]["n"], 3)
        self.assertEqual(result["common"]["n"], 1)
        self.assertEqual(result["support_dice"], 0.5)
        self.assertEqual(result["common"]["bias"], 3)
        self.assertIsNone(result["common"]["r"])
        self.assertAlmostEqual(result["diagonal"]["mae"], 10 / 84)

    def test_zero_fa_with_nonzero_weight_is_defined(self):
        weights = matrix((0, 1, 1))
        x = {"sift2_fbc": weights, "mean_fa": matrix()}
        y = {"sift2_fbc": weights, "mean_fa": matrix((0, 1, 0.5))}
        result = edge_scores(x, y, "mean_fa")
        self.assertEqual(result["common"]["mae"], 0.5)
        self.assertEqual(result["support_dice"], 1)

    def test_paired_median(self):
        summary = medians([timing(2, 4), timing(10, 40)])
        self.assertEqual(summary["speedup"], 3)
        self.assertIsNone(medians([0.6, None]))

    def test_receipts(self):
        with tempfile.TemporaryDirectory() as temporary:
            original, candidate = (
                Path(temporary) / k for k in ("original", "candidate")
            )
            for root, n in [(original, 4), (candidate, 6)]:
                case = root / "case01"
                case.mkdir(parents=True)
                data = {
                    "case": 1,
                    "binding": "shared",
                    "host": "private",
                    "seed": 0,
                    "seeds": 10000,
                    "track_count": n,
                    "seconds": n + 2,
                    "steps": {"track": 1},
                    "artifacts": {},
                }
                if root == candidate:
                    data.update(
                        source_sha256="1" * 64, max_allocated_bytes=120, gpu="H200"
                    )
                for key in ("count", "sift2_fbc", "mean_fa", "mean_length"):
                    csv = case / (key + ".csv")
                    np.savetxt(
                        csv, matrix((0, 1, n if key == "count" else 1)), delimiter=","
                    )
                    data["artifacts"][csv.name] = sha256(csv.read_bytes()).hexdigest()
                receipt = case / "final.json"
                receipt.write_text(json.dumps(data))
            report = score(original, candidate, [1])
            self.assertEqual(report["totals"]["fnit_tracks"], 6)
            self.assertEqual(report["median"]["times"]["complete"]["speedup"], 0.75)
            self.assertNotIn("private", json.dumps(report, allow_nan=False))
            with self.assertRaises(FileNotFoundError):
                score(original, candidate)
            for key, bad in [
                ("binding", "wrong"),
                ("seed", 1),
                ("track_count", 3),
                ("seconds", 0),
            ]:
                receipt.write_text(json.dumps({**data, key: bad}))
                with self.assertRaises(ValueError):
                    score(original, candidate, [1])
            receipt.write_text(json.dumps(data))
            (case / "count.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                score(original, candidate, [1])


if __name__ == "__main__":
    unittest.main()
