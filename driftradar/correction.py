"""Multiple testing correction across per-feature drift tests.

Testing F features every evaluation at alpha each inflates the family-wise
false alarm rate to roughly 1 - (1 - alpha)^F. These procedures spend a
single alert budget across the whole feature set instead.
"""

from __future__ import annotations

import numpy as np


def bonferroni(p_values: list[float], alpha: float) -> list[bool]:
    """Reject H0 where p < alpha / m. Controls family-wise error rate."""
    m = len(p_values)
    if m == 0:
        return []
    threshold = alpha / m
    return [p < threshold for p in p_values]


def benjamini_hochberg(p_values: list[float], alpha: float) -> list[bool]:
    """Benjamini-Hochberg step-up procedure. Controls false discovery rate.

    Sort p-values ascending, find the largest k with p_(k) <= k/m * alpha,
    reject hypotheses 1..k. Returns rejection flags in the original order.
    """
    m = len(p_values)
    if m == 0:
        return []
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = alpha * (np.arange(1, m + 1) / m)
    below = ranked <= thresholds
    rejected = np.zeros(m, dtype=bool)
    if below.any():
        k = int(np.max(np.nonzero(below)[0]))
        rejected[order[: k + 1]] = True
    return rejected.tolist()


def no_correction(p_values: list[float], alpha: float) -> list[bool]:
    """Naive per-feature testing at alpha. Kept for the benchmark baseline."""
    return [p < alpha for p in p_values]


PROCEDURES = {"bh": benjamini_hochberg, "bonferroni": bonferroni, "none": no_correction}
