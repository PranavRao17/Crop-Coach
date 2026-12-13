"""Evaluate any scorer on a list of photos. The single entry point used for validation and testing.

A scorer is any object with score(image, boxes) -> one score per box (higher = better crop).
A photo is any object with photo_id, load_image(), boxes, mos and, optionally:
  center_index  position of the center crop among the boxes (None for GAICD photos)
  full_index    position of the uncropped photo among the boxes (None for GAICD photos)

The uncropped photo is rated by humans but is NOT a model candidate: no training crop ever covers the
whole photo, so model scores for it are pure extrapolation (both models scored it highest on every
photo; see CLAUDE.md step 6). It is removed before the scorer sees the boxes, and every metric is
computed over the remaining crops. Its MOS is used only for "beats_original": is the suggested crop
better than not cropping at all?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np
import pandas as pd

from cropcoach import metrics

PRIMARY = ["srcc", "top1_quality"]
SECONDARY = ["beats_center", "picks_center", "beats_original"]


class Scorer(Protocol):
    def score(self, image, boxes: np.ndarray) -> np.ndarray: ...


@dataclass
class EvalResult:
    name: str
    per_photo: pd.DataFrame  # one row per photo: photo_id and every metric (kept for paired tests)

    @property
    def summary(self) -> pd.Series:
        """Mean of each metric over photos (NaN values, i.e. undefined photos, are skipped), plus counts."""
        cols = [c for c in PRIMARY + SECONDARY if c in self.per_photo]
        out = self.per_photo[cols].mean()
        out["n_photos"] = len(self.per_photo)
        out.name = self.name
        return out


def model_candidates(photo) -> np.ndarray:
    """Indices of the boxes a model chooses among: every box except the uncropped photo."""
    full = getattr(photo, "full_index", None)
    return np.array([i for i in range(len(photo.boxes)) if i != full], dtype=int)


def evaluate(scorer: Scorer, photos: Iterable, name: str | None = None) -> EvalResult:
    """Score every photo's model candidates with `scorer` and compute the per-photo metrics."""
    photos = list(photos)
    scores = [scorer.score(p.load_image(), np.asarray(p.boxes, dtype=float)[model_candidates(p)]) for p in photos]
    return evaluate_scores(photos, scores, name or type(scorer).__name__)


def evaluate_scores(photos: list, all_scores: list[np.ndarray], name: str) -> EvalResult:
    """Metrics for scores that were already computed (one array per photo, in the same order).

    Each array has one score per model candidate (see model_candidates), in box order.

    Used when tuning from cached features; evaluate() goes through here too, so the metrics are identical.
    """
    rows = []
    for photo, s in zip(photos, all_scores, strict=True):
        keep = model_candidates(photo)
        mos = np.asarray(photo.mos, dtype=float)[keep]
        scores = np.asarray(s, dtype=float).reshape(-1)
        if len(scores) != len(keep):
            raise ValueError(f"{photo.photo_id}: scorer returned {len(scores)} scores for {len(keep)} candidates")
        row = {
            "photo_id": photo.photo_id,
            "n_candidates": len(keep),
            "srcc": metrics.srcc(scores, mos),
            "top1_quality": metrics.top1_quality(scores, mos),
        }
        center = getattr(photo, "center_index", None)
        if center is not None:
            c = int(np.flatnonzero(keep == center)[0])  # its position among the model candidates
            row["beats_center"] = metrics.beats_center(scores, mos, c)
            row["picks_center"] = metrics.picks_center(scores, c)
        full = getattr(photo, "full_index", None)
        if full is not None:
            row["beats_original"] = metrics.beats_mos(scores, mos, float(photo.mos[full]))
        rows.append(row)
    return EvalResult(name, pd.DataFrame(rows))


def compare(results: list[EvalResult]) -> pd.DataFrame:
    """One table: a row per scorer, a column per metric."""
    return pd.DataFrame([r.summary for r in results])
