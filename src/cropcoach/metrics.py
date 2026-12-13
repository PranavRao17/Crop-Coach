"""Per-photo metrics. Each takes one photo's predicted scores and human MOS (one value per candidate).

Averaging over photos happens in cropcoach.evaluate. Definitions are fixed in CLAUDE.md
("Course requirements > Metrics") and were chosen before seeing any results.

Ties in predicted scores: if several candidates share the top score, the "pick" is each of them with
equal probability, and the metric is its expected value. Without this, a scorer that gives every crop
the same score would get whichever box happens to come first for free.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def _check(scores: np.ndarray, mos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores, mos = np.asarray(scores, dtype=float), np.asarray(mos, dtype=float)
    if scores.shape != mos.shape or scores.ndim != 1:
        raise ValueError(f"scores {scores.shape} and mos {mos.shape} must be 1-D and the same length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores contain NaN or inf")
    return scores, mos


def top_picks(scores: np.ndarray) -> np.ndarray:
    """Indices of every candidate that shares the highest score."""
    scores = np.asarray(scores, dtype=float)
    return np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))


def srcc(scores, mos) -> float:
    """Spearman rank correlation over all candidates of one photo (ties get average ranks).

    NaN when either side is constant (correlation undefined); such photos are left out of the mean.
    """
    scores, mos = _check(scores, mos)
    if np.ptp(scores) == 0 or np.ptp(mos) == 0:
        return float("nan")
    return float(spearmanr(scores, mos).statistic)


def top1_quality(scores, mos) -> float:
    """(MOS of the pick - lowest MOS) / (highest MOS - lowest MOS). 1 = best crop, 0 = worst.

    NaN when every candidate has the same MOS (skipped, as the definition says).
    """
    scores, mos = _check(scores, mos)
    spread = np.ptp(mos)
    if spread == 0:
        return float("nan")
    return float(np.mean((mos[top_picks(scores)] - mos.min()) / spread))


def beats_mos(scores, mos, reference_mos: float) -> float:
    """1 if the pick's MOS is above reference_mos, 0.5 on a tie, 0 below (expected over tied picks)."""
    scores, mos = _check(scores, mos)
    diff = mos[top_picks(scores)] - reference_mos
    return float(np.mean(np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0))))


def beats_center(scores, mos, center_index: int) -> float:
    """beats_mos against the center crop's MOS. Picking the center crop itself is a tie (0.5)."""
    return beats_mos(scores, mos, float(np.asarray(mos, dtype=float)[center_index]))


def picks_center(scores, center_index: int) -> float:
    """Probability that the pick is the center crop itself (1/k if it is one of k tied top boxes)."""
    picks = top_picks(scores)
    return float(np.mean(picks == center_index))
