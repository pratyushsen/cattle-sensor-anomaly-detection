"""Repeat the entire benchmark on five independent synthetic herds."""

import csv
from pathlib import Path

import numpy as np

from .benchmark import benchmark
from .data import simulate
from .detectors import MODELS


def main():
    output = Path("build/reports/replicates.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", *MODELS])
        scores = []
        for seed in range(42, 47):
            _, _, results = benchmark(*simulate(seed))
            scores.append([results[name]["f1"] for name in MODELS])
            writer.writerow([seed, *scores[-1]])
    for name, values in zip(MODELS, np.array(scores).T):
        print(f"{name:16} F1 {values.mean():.3f} ± {values.std(ddof=1):.3f}")


if __name__ == "__main__":
    main()
