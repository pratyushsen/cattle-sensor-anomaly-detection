"""Emit one JSON alert at the start of each above-threshold run."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .data import FIELDS, HEADER, TEST, timestamp
from .detectors import MODELS, score, standardize


class Monitor:
    """Stateful scorer for known cows, initialized at the test boundary."""

    def __init__(self, model):
        self.model = model
        self.history = model["history"].copy()
        self.index = {f"C{i + 1:02}": i for i in range(len(self.history))}
        self.next_step = [TEST] * len(self.history)
        self.active = np.zeros((len(self.history), len(MODELS)), dtype=bool)

    def update(self, row):
        cow = row["cow_id"]
        if cow not in self.index:
            raise ValueError(f"Unknown cow {cow!r}")
        i = self.index[cow]
        t = self.next_step[i]
        if row["timestamp"] != timestamp(t):
            raise ValueError(
                f"Expected {timestamp(t)} for {cow}, got {row['timestamp']}"
            )
        raw = np.array([float(row[name]) for name in FIELDS])
        if not np.isfinite(raw).all() or not (0 <= raw[1] <= 30 and 0 <= raw[2] <= 100):
            raise ValueError("Nonfinite reading or value outside sensor range")
        z = standardize(self.model, i, raw[None], t)
        scores = score(self.model, i, self.history[i], z)[0]
        positive = scores >= self.model["thresholds"]
        starts = positive & ~self.active[i]
        self.active[i] = positive
        self.history[i] = np.vstack([self.history[i, 1:], z])
        self.next_step[i] += 1
        return scores, starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("build/model.npz"))
    parser.add_argument("--input", type=argparse.FileType("r"), default=sys.stdin)
    parser.add_argument("--detector", choices=MODELS, default=MODELS[0])
    args = parser.parse_args()
    j = MODELS.index(args.detector)
    with np.load(args.model, allow_pickle=False) as bundle:
        monitor = Monitor(dict(bundle))
    reader = csv.DictReader(args.input)
    if reader.fieldnames != list(HEADER):
        parser.error("Expected CSV header " + ",".join(HEADER))
    try:
        for row in reader:
            scores, starts = monitor.update(row)
            if starts[j]:
                print(
                    json.dumps(
                        {
                            "timestamp": row["timestamp"],
                            "cow_id": row["cow_id"],
                            "detector": args.detector,
                            "score": round(float(scores[j]), 5),
                            "threshold": round(
                                float(monitor.model["thresholds"][j]), 5
                            ),
                            "readings": {name: float(row[name]) for name in FIELDS},
                        }
                    ),
                    flush=True,
                )
    except (TypeError, ValueError) as exc:
        parser.error(f"Line {reader.line_num}: {exc}")


if __name__ == "__main__":
    main()
