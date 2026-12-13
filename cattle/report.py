"""Package only test observations and training baselines into an offline report."""

import json
from pathlib import Path

from .data import DAY, END, EVENTS, TEST, timestamp
from .evaluate import runs


def render(x, labels, model, scores, summary, output):
    cows = []
    for i, series in enumerate(x):
        y = labels[i, TEST:]
        cows.append(
            {
                "name": f"C{i + 1:02}",
                "values": series[TEST:].tolist(),
                "normal": model["baseline"][i].round(3).tolist(),
                "scores": scores[i].round(8).tolist(),
                "episodes": [
                    [int(a), int(b), EVENTS[y[a]].replace("_", " ").capitalize()]
                    for a, b in runs(y > 0)
                ],
            }
        )
    payload = {
        "summary": summary,
        "cows": cows,
        "slots": DAY,
        "dates": [timestamp(t) for t in range(TEST, END + 1)],
    }
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    output.write_text(
        template.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))),
        encoding="utf-8",
    )
