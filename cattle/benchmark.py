"""Generate data, fit models, calibrate thresholds, and evaluate once on later data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import DAY, END, EVENTS, TEST, TRAIN, simulate, timestamp, write_dataset
from .detectors import HISTORY, MODELS, fit, score_interval, standardize
from .evaluate import calibrate, metrics
from .report import render


def benchmark(x, labels):
    model = fit(x[:, :TRAIN])
    valid = score_interval(model, x, TRAIN, TEST)
    thresholds = np.array(
        [calibrate(valid[:, :, j], labels[:, TRAIN:TEST]) for j in range(len(MODELS))]
    )
    model["thresholds"] = thresholds
    model["history"] = np.stack(
        [
            standardize(model, i, cow[TEST - HISTORY : TEST], TEST - HISTORY)
            for i, cow in enumerate(x)
        ]
    )
    scores = score_interval(model, x, TEST, END)
    results = {}
    for j, name in enumerate(MODELS):
        val_metrics = metrics(valid[:, :, j] >= thresholds[j], labels[:, TRAIN:TEST])
        results[name] = dict(
            threshold=float(thresholds[j]),
            validation_f1=val_metrics["f1"],
            **metrics(scores[:, :, j] >= thresholds[j], labels[:, TEST:]),
        )
    return model, scores, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("build"))
    args = parser.parse_args()
    x, labels = simulate(args.seed)
    write_dataset(args.out / "data", x, labels)
    model, scores, results = benchmark(x, labels)
    np.savez_compressed(args.out / "model.npz", **model)
    report = args.out / "reports"
    report.mkdir(exist_ok=True)
    summary = {
        "seed": args.seed,
        "cows": len(x),
        "days": END // DAY,
        "test_start": timestamp(TEST),
        "test_samples": int(labels[:, TEST:].size),
        "models": results,
    }
    (report / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (report / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["timestamp", "cow_id", "event", *MODELS])
        for t in range(TEST, END):
            for i in range(len(x)):
                writer.writerow(
                    [
                        timestamp(t),
                        f"C{i + 1:02}",
                        EVENTS[labels[i, t]],
                        *scores[i, t - TEST],
                    ]
                )
    for name, row in results.items():
        print(
            f"{name:16} F1 {row['f1']:.3f}   precision {row['precision']:.3f}   "
            f"recall {row['recall']:.3f}   events {row['detected']}/{row['events']}"
        )
    render(x, labels, model, scores, summary, report / "index.html")


if __name__ == "__main__":
    main()
