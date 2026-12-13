import csv
import gzip
import json
import unittest
from pathlib import Path

import numpy as np

from cattle.benchmark import benchmark
from cattle.data import END, HEADER, TEST, TRAIN, rows, simulate, timestamp
from cattle.detectors import MODELS, profile, score_interval
from cattle.evaluate import calibrate, metrics
from cattle.rnn import loss_and_grad
from cattle.stream import Monitor


class Algorithms(unittest.TestCase):
    def test_matrix_profile_matches_exhaustive_search(self):
        rng = np.random.default_rng(4)
        query = rng.normal(size=(300, 4, 3))
        ref = query[::20].copy()
        expected = [min(np.linalg.norm(w - r) for r in ref) for w in query]
        np.testing.assert_allclose(profile(query, ref), expected)

    def test_recurrent_gradient(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(4, 6, 3))
        y = rng.normal(size=(4, 3))
        weights = [
            rng.normal(0, 0.2, shape) for shape in [(3, 2), (2, 2), (2,), (2, 3), (3,)]
        ]
        _, grads = loss_and_grad(weights, x, y)
        eps = 1e-6
        for w, grad in zip(weights, grads):
            for idx in np.ndindex(w.shape):
                original = w[idx]
                w[idx] = original + eps
                plus, _ = loss_and_grad(weights, x, y)
                w[idx] = original - eps
                minus, _ = loss_and_grad(weights, x, y)
                w[idx] = original
                self.assertAlmostEqual(grad[idx], (plus - minus) / (2 * eps), places=7)

    def test_calibration_respects_tied_scores(self):
        s = np.array([5, 4, 4, 4, 1])
        y = np.array([1, 1, 0, 0, 0])
        self.assertEqual(calibrate(s, y), 5)
        with self.assertRaises(ValueError):
            calibrate(s, np.zeros_like(y))

    def test_event_boundaries_and_false_runs(self):
        y = np.array([[1, 1, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0]])
        pred = np.array([[0, 1, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0]], dtype=bool)
        result = metrics(pred, y)
        self.assertEqual((result["events"], result["detected"]), (3, 2))
        self.assertEqual(result["median_delay_min"], 15)
        self.assertEqual(result["false_runs"], 1)
        self.assertAlmostEqual(result["f1"], 4 / 7)


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = simulate()
        cls.model, cls.scores, cls.results = benchmark(cls.x, cls.y)

    def test_training_is_clean_and_data_repeats(self):
        x, y = simulate()
        self.assertFalse(y[:, :TRAIN].any())
        self.assertEqual(x.shape, (12, END, 3))
        np.testing.assert_array_equal(self.x, x)
        np.testing.assert_array_equal(self.y, y)

    def test_snapshot_matches_regenerated_results(self):
        root = Path(__file__).resolve().parents[1]
        expected = json.loads((root / "reports/metrics.json").read_text())["models"]
        for name in MODELS:
            for key in ["threshold", "f1", "fp", "tp", "fn", "detected", "false_runs"]:
                self.assertAlmostEqual(
                    self.results[name][key], expected[name][key], places=6
                )
        with gzip.open(root / "data/herd.csv.gz", "rt") as stream:
            data = csv.reader(stream)
            self.assertEqual(next(data), [*HEADER, "event"])
            for actual, row in zip(data, rows(self.x, self.y), strict=True):
                self.assertEqual(actual, list(map(str, row)))

    def test_changing_future_readings_leaves_past_unchanged(self):
        x = self.x.copy()
        x[:, TEST + 10 :] += 20
        changed = score_interval(self.model, x, TEST, TEST + 18)
        np.testing.assert_allclose(changed[:, :10], self.scores[:, :10])

    def test_test_labels_do_not_affect_model_or_thresholds(self):
        y = self.y.copy()
        y[:, TEST:] = 0
        model, scores, _ = benchmark(self.x, y)
        np.testing.assert_allclose(model["thresholds"], self.model["thresholds"])
        np.testing.assert_allclose(scores, self.scores)

    def test_replay_matches_batch_across_the_entire_herd(self):
        monitor = Monitor(self.model)
        online = []
        starts = []
        root = Path(__file__).resolve().parents[1]
        with (root / "data/replay.csv").open() as stream:
            for row in csv.DictReader(stream):
                score, alert = monitor.update(row)
                online.append(score)
                starts.append(alert)
        offline = self.scores.transpose(1, 0, 2).reshape(-1, len(MODELS))
        np.testing.assert_allclose(online, offline, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(
            np.array(online) >= self.model["thresholds"],
            offline >= self.model["thresholds"],
        )
        np.testing.assert_array_equal(
            np.sum(starts, axis=0), [self.results[m]["alert_runs"] for m in MODELS]
        )

    def test_rejects_invalid_readings_before_mutating_state(self):
        monitor = Monitor(self.model)
        row = dict(zip(HEADER, next(rows(self.x, start=TEST))))
        for bad in [
            {"cow_id": "other"},
            {"activity": np.nan},
            {"rumination_min": 31},
            {"timestamp": timestamp(TEST + 1)},
        ]:
            with self.assertRaises(ValueError):
                monitor.update({**row, **bad})
        monitor.update(row)
        with self.assertRaises(ValueError):
            monitor.update(row)


if __name__ == "__main__":
    unittest.main()
