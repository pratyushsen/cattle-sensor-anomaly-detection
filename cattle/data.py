"""Generate a repeatable synthetic cohort. Time is always UTC."""

import csv
import gzip
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

START = datetime(2025, 1, 1, tzinfo=UTC)
STEP = timedelta(minutes=30)
DAY = 48
TRAIN = 21 * DAY
WEEK = 7 * DAY
TEST = TRAIN + WEEK
END = TEST + WEEK
FIELDS = ("temperature_c", "rumination_min", "activity")
HEADER = ("timestamp", "cow_id", *FIELDS)
EVENTS = ("normal", "warm_and_quiet", "low_rumination", "high_activity")


def timestamp(i):
    return (START + int(i) * STEP).isoformat().replace("+00:00", "Z")


def simulate(seed=42, cows=12):
    """Return (animal, time, channel) readings and separate event codes."""
    rng = np.random.default_rng(seed)
    values = np.empty((cows, END, 3))
    labels = np.zeros((cows, END), dtype=int)
    t = np.arange(END)
    for i in range(cows):
        phase = 2 * np.pi * (t / DAY - rng.normal(0, 0.018))
        daytime = -np.cos(phase - 0.45)
        feeding = np.cos(2 * phase - 3.4)
        base = np.column_stack(
            [
                38.55 - 0.24 * np.cos(phase - 1.35),
                10.8 - 3.9 * daytime - 1.1 * feeding,
                32 + 14 * daytime + 8 * feeding,
            ]
        )
        # Activity and rumination often move in opposite directions.
        noise = rng.normal(size=(END, 3))
        noise[:, 1] = 0.87 * noise[:, 1] - 0.49 * noise[:, 2]
        for j in range(1, END):
            noise[j] = 0.55 * noise[j - 1] + np.sqrt(1 - 0.55**2) * noise[j]
        offsets = rng.normal(size=3) * [0.13, 1.0, 3]
        daily = rng.normal(size=(35, 3)) * [0.055, 0.75, 2.5]
        x = base + offsets + daily[t // DAY] + noise * [0.14, 2.4, 6.8]

        # A clean reference interval, then independent validation and test weeks.
        for start in (TRAIN, TEST):
            for block, code in enumerate(rng.permutation([1, 2, 3])):
                left = start + block * 112 + rng.integers(6, 87)
                right = left + rng.integers(5, 17)
                delta = np.array([[0.8, -4, -12], [0.15, -8, -8], [0.22, -4, 30]])[
                    code - 1
                ]
                x[left:right] += rng.uniform(0.65, 1.35) * delta
                labels[i, left:right] = code
        values[i] = np.clip(x, [36, 0, 0], [42, 30, 100])
    return np.round(values, 3), labels


def rows(values, labels=None, start=0):
    for t in range(start, values.shape[1]):
        for i in range(len(values)):
            row = [timestamp(t), f"C{i + 1:02}", *values[i, t]]
            if labels is not None:
                row.append(EVENTS[labels[i, t]])
            yield row


def write_dataset(folder: Path, x, labels):
    folder.mkdir(exist_ok=True, parents=True)
    # Fixed gzip header for reproducible files.
    with gzip.GzipFile(filename=folder / "herd.csv.gz", mode="wb", mtime=0) as stream:
        stream.write((",".join((*HEADER, "event")) + "\n").encode())
        for row in rows(x, labels):
            stream.write((",".join(map(str, row)) + "\n").encode())
    with (folder / "replay.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows(x, start=TEST))
