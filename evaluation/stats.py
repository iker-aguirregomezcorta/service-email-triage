"""Small statistics helpers: bootstrap confidence intervals and calibration error."""
from __future__ import annotations

import random


def bootstrap_ci(hits: list[float], n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean of 0/1 (or numeric) outcomes."""
    if not hits:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(hits)
    means = sorted(sum(hits[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return (round(means[int(n * alpha / 2)], 3), round(means[int(n * (1 - alpha / 2)) - 1], 3))


def ece(confidences: list[float], correct: list[int], bins: int = 10) -> float:
    """Expected calibration error: how far confidence is from accuracy, on average."""
    total, err = len(confidences), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if lo < c <= hi or (b == 0 and c == 0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            conf = sum(confidences[i] for i in idx) / len(idx)
            err += len(idx) / total * abs(acc - conf)
    return round(err, 4)
