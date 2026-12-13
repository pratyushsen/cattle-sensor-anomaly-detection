"""Threshold selection and evaluation with separate point and event metrics."""

import numpy as np


def calibrate(scores, truth):
    """Find the validation F1 maximum, evaluating tied scores together."""
    order = np.argsort(-scores.ravel())
    s = scores.ravel()[order]
    y = truth.ravel()[order].astype(bool)
    if not y.any() or y.all():
        raise ValueError("Validation requires both positive and negative samples")
    tp = np.cumsum(y)
    f1 = 2 * tp / (np.arange(1, len(y) + 1) + y.sum())
    ends = np.r_[s[:-1] != s[1:], True]
    return float(s[np.argmax(np.where(ends, f1, -1))])


def runs(mask):
    edges = np.diff(np.r_[0, mask, 0])
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def metrics(pred, truth):
    truth = truth.astype(bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    delays = []
    events = false_runs = starts = 0
    for alarms, actual in zip(pred, truth):
        for a, b in runs(actual):
            events += 1
            hits = np.flatnonzero(alarms[a:b])
            if hits.size:
                delays.append(int(hits[0]) * 30)
        for a, b in runs(alarms):
            starts += 1
            if not actual[a:b].any():
                false_runs += 1
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": int(truth.size - tp - fp - fn),
        "events": events,
        "detected": len(delays),
        "median_delay_min": float(np.median(delays)) if delays else None,
        "alert_runs": starts,
        "false_runs": false_runs,
    }
