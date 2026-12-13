# Anomaly detection on cattle sensor data

How quickly can a change in body temperature, rumination or activity trigger an alert? This project compares **Mahalanobis distance**, a **recurrent neural network (RNN)** and a **multivariate matrix profile** using the same time-ordered sensor readings. A streaming monitor scores each new reading and emits a JSON alert when an anomaly begins.

**All data are synthetic.** The generator simulates 12 cows over 35 days at 30-minute intervals. The benchmark measures detection of injected changes. It cannot establish animal health, clinical accuracy or the performance of a device on a farm.

[Interactive report](reports/index.html) · [Test metrics](reports/metrics.json) · [Per-reading scores](reports/scores.csv) · [Five-run comparison](reports/replicates.csv)

![Report for cow C01 showing a rise in temperature alongside drops in rumination and activity, with threshold crossings highlighted](reports/preview.png)

## Explore two examples

Download the repository and open `reports/index.html` in a browser. The report works offline without Python. Select a cow and episode, then click each detector to compare the flagged readings. Hover over a plot to see exact values.

- **C01, January 30, 09:30 UTC.** Temperature rises to 39.235 °C as rumination falls to 5.074 minutes. All three methods flag all 16 readings during the episode.
- **C01, February 4, 09:00 UTC.** A high-activity episode lasts seven readings. Mahalanobis flags just one. The RNN and matrix profile miss the entire episode. This example shows why counting detected episodes alone can overstate coverage.

## Results

The default run uses seed 42. The final seven days contain 4,032 readings, including 391 anomalous readings across 36 episodes.

| Detector | Precision | Recall | F1 | Episodes detected | False alert runs | F1 across five seeds¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mahalanobis | 0.923 | 0.885 | **0.903** | 36/36 | 25 | 0.875 ± 0.021 |
| Matrix profile | 0.754 | 0.864 | 0.806 | 34/36 | **14** | 0.785 ± 0.017 |
| RNN | 0.709 | 0.642 | 0.674 | 35/36 | 92 | 0.649 ± 0.032 |

¹ Mean and sample standard deviation after regenerating the herd, training and recalibrating for each seed from 42 through 46. Each run uses the same simulation rules.

Mahalanobis gave the highest pointwise F1 in every run. In the default run it found 346 anomalous readings, missed 45 and incorrectly flagged 29 normal readings. The matrix profile produced fewer false alert runs, even though it flagged more normal readings. Its overlapping windows can keep scores high for several samples after an episode ends.

**Counting rules.** Precision, recall and F1 pool individual test readings across cows. F1 is `2 TP / (2 TP + FP + FN)`. An episode counts as detected if at least one flag overlaps it. Delay is measured from the first injected reading to the first overlapping flag, excluding misses. A run is a sequence of consecutive flags for one cow. A false run has no overlap with an episode. One episode can produce several alerts if the score drops below the threshold and later rises again.

## Reproduce the benchmark

Use Python 3.12 from the repository root. Only NumPy and SciPy are required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m cattle.benchmark
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The benchmark generates the data, trains the models, selects thresholds and writes a new report to `build/reports/index.html`. The committed files in `data/` and `reports/` remain unchanged.

```bash
# Repeat all five runs and write build/reports/replicates.csv
python -m cattle.replicate

# Try a new herd in a separate directory
python -m cattle.benchmark --seed 99 --out build/seed99
```

## Replay the alert stream

Run the benchmark first to create `build/model.npz`. The monitor reads unlabeled CSV rows from a file or standard input. It emits one JSON line immediately when a detector crosses its threshold. Replay processes the week as fast as rows arrive.

```bash
python -m cattle.stream --input build/data/replay.csv > build/alerts.jsonl
python -m cattle.stream --detector RNN --input build/data/replay.csv
python -m cattle.stream --detector "Matrix profile" < build/data/replay.csv
```

Example Mahalanobis alert from the default replay, formatted for readability.

```json
{
  "timestamp": "2025-01-30T09:30:00Z",
  "cow_id": "C01",
  "detector": "Mahalanobis",
  "score": 6.84395,
  "threshold": 3.71967,
  "readings": {
    "temperature_c": 39.235,
    "rumination_min": 5.074,
    "activity": 28.811
  }
}
```

Each cow starts with the last six validation readings as context and an inactive alert state. Rows from different cows may interleave. Each cow's first row must be at `2025-01-29T00:00:00Z`, followed by exact 30-minute increments. The monitor rejects unknown cows, out-of-order rows, gaps and nonfinite values. A restart resets the replay. There is no device connection or notification service.

## Experiment design

| Period (UTC) | Readings | Purpose |
| --- | ---: | --- |
| Jan 1–21 | 12,096 | Learn normal daily cycles, scales, covariance, reference windows and RNN weights |
| Jan 22–28 | 4,032 | Choose each detector's threshold by maximizing pointwise validation F1 |
| Jan 29–Feb 4 | 4,032 | Freeze parameters and thresholds, then score later readings from the same cows |

For each cow and channel, subtract the training mean for that half-hour of the day and divide by the training standard deviation of the residuals. This lets the same observed activity have a different meaning at noon and at midnight. No window crosses animals or uses future readings. Only validation labels influence threshold selection. Scores equal to the threshold count as positive.

| Detector | Anomaly score |
| --- | --- |
| [Mahalanobis distance](cattle/detectors.py) | Distance of the current three-channel residual from zero using a regularized inverse covariance estimated across the training herd. |
| [RNN](cattle/rnn.py) | Euclidean forecast error for the current reading given the previous six. A 12-unit tanh Elman network learns by backpropagation through time with Adam for 12 epochs. |
| [Matrix profile](cattle/detectors.py) | Minimum Euclidean distance between the latest four-reading window and all 1,005 training windows for the same cow. This exact AB join uses globally scaled residuals per cow and preserves level shifts by omitting per-window normalization. |

## Data and limitations

[The generator](cattle/data.py) combines circadian cycles, cow-specific offsets, day-to-day variation and correlated noise. Each cow receives one warm-and-quiet, one low-rumination and one high-activity episode in each of the validation and test weeks. Durations vary from 5 to 16 readings. These patterns are modeling assumptions.

| Field | Meaning |
| --- | --- |
| `timestamp` | ISO 8601 UTC sampling time |
| `cow_id` | Synthetic identifier from C01 to C12 |
| `temperature_c` | Simulated body temperature in degrees Celsius |
| `rumination_min` | Minutes spent ruminating in a 30-minute interval, from 0 to 30 |
| `activity` | Unitless simulated activity index from 0 to 100 |
| `event` | Ground truth category, present only in the labeled dataset and evaluation outputs |

[herd.csv.gz](data/herd.csv.gz) contains all 20,160 readings. [replay.csv](data/replay.csv) contains only test inputs. Both files are generated locally and require no downloads or API keys.

The clean training period, fixed sampling rate and abrupt changes simplify detection. Scores could change substantially with gradual illness, device drift, missing packets or a different herd. Field use would require independent labeled data, device-specific calibration, a missing-data policy and a review of false alarms with animal-care staff.

## Verification

[Tests](tests/test_benchmark.py) check RNN gradients numerically, compare profile distances with exhaustive search, verify time ordering and threshold ties, and compare every streaming score and decision with the batch benchmark. [GitHub Actions](.github/workflows/check.yml) runs the tests and publishes the regenerated report and alert log as workflow artifacts.
