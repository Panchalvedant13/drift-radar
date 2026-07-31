"""Drift detectors.

scipy provides the two-sample statistics (ks_2samp, chi2_contingency). This
module wraps them with the plumbing production streams need: category
alignment between reference and live windows, guards for degenerate inputs,
and Population Stability Index as a magnitude measure to complement p-values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class DetectorResult:
    """Outcome of one detector run on one feature."""

    feature: str
    kind: str  # "numeric", "categorical" or "prediction"
    statistic: float
    p_value: float
    psi: float | None = None


def ks_numeric(feature: str, reference: np.ndarray, current: np.ndarray,
               kind: str = "numeric") -> DetectorResult:
    """Two-sample Kolmogorov-Smirnov test between reference and live window."""
    if len(reference) < 2 or len(current) < 2:
        raise ValueError(f"KS test for {feature} needs at least 2 samples per side")
    stat, p = stats.ks_2samp(reference, current, method="asymp")
    return DetectorResult(feature=feature, kind=kind, statistic=float(stat), p_value=float(p))


def _aligned_counts(ref_counts: dict[str, int], cur_counts: dict[str, int]):
    categories = sorted(set(ref_counts) | set(cur_counts))
    ref = np.array([ref_counts.get(c, 0) for c in categories], dtype=np.float64)
    cur = np.array([cur_counts.get(c, 0) for c in categories], dtype=np.float64)
    return categories, ref, cur


def chi2_categorical(feature: str, ref_counts: dict[str, int],
                     cur_counts: dict[str, int]) -> DetectorResult:
    """Chi-squared homogeneity test between reference and live category counts.

    Categories are aligned on the union of both windows. A pseudo-count of 0.5
    is added to every cell (Haldane-Anscombe style) so categories that appear
    on only one side do not produce zero expected frequencies, which
    chi2_contingency rejects outright.
    """
    if not ref_counts or not cur_counts:
        raise ValueError(f"chi-squared test for {feature} needs non-empty counts on both sides")
    _, ref, cur = _aligned_counts(ref_counts, cur_counts)
    table = np.vstack([ref, cur]) + 0.5
    stat, p, _, _ = stats.chi2_contingency(table)
    psi = psi_categorical(ref_counts, cur_counts)
    return DetectorResult(
        feature=feature, kind="categorical", statistic=float(stat), p_value=float(p), psi=psi
    )


def psi_categorical(ref_counts: dict[str, int], cur_counts: dict[str, int],
                    eps: float = 1e-4) -> float:
    """Population Stability Index over aligned category proportions.

    PSI is a magnitude measure, not a test: rule-of-thumb bands are
    < 0.1 stable, 0.1 to 0.25 moderate shift, > 0.25 major shift.
    """
    _, ref, cur = _aligned_counts(ref_counts, cur_counts)
    ref_p = np.clip(ref / max(ref.sum(), 1.0), eps, None)
    cur_p = np.clip(cur / max(cur.sum(), 1.0), eps, None)
    ref_p = ref_p / ref_p.sum()
    cur_p = cur_p / cur_p.sum()
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_numeric(reference: np.ndarray, current: np.ndarray, bins: int = 10,
                eps: float = 1e-4) -> float:
    """PSI over deciles of the reference distribution."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    ref_hist, _ = np.histogram(reference, bins=edges)
    cur_hist, _ = np.histogram(current, bins=edges)
    ref_p = np.clip(ref_hist / max(ref_hist.sum(), 1), eps, None)
    cur_p = np.clip(cur_hist / max(cur_hist.sum(), 1), eps, None)
    ref_p = ref_p / ref_p.sum()
    cur_p = cur_p / cur_p.sum()
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
