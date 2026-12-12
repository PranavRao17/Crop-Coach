"""Evaluate any scorer on a list of photos. The single entry point used for validation and testing.

A scorer is any object with score(image, boxes) -> one score per box (higher = better crop).
A photo is any object with photo_id, load_image(), boxes, mos and, optionally, center_index
(the position of the center crop among the candidates; None for GAICD photos).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np
import pandas as pd

from cropcoach import metrics

PRIMARY = ["srcc", "top1_quality"]
SECONDARY = ["beats_center", "picks_center"]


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


def evaluate(scorer: Scorer, photos: Iterable, name: str | None = None) -> EvalResult:
    """Score every photo's candidates with `scorer` and compute the per-photo metrics."""
    rows = []
    for photo in photos:
        boxes = np.asarray(photo.boxes, dtype=float)
        scores = np.asarray(scorer.score(photo.load_image(), boxes), dtype=float).reshape(-1)
        if len(scores) != len(boxes):
            raise ValueError(f"{photo.photo_id}: scorer returned {len(scores)} scores for {len(boxes)} boxes")
        row = {
            "photo_id": photo.photo_id,
            "n_candidates": len(boxes),
            "srcc": metrics.srcc(scores, photo.mos),
            "top1_quality": metrics.top1_quality(scores, photo.mos),
        }
        center = getattr(photo, "center_index", None)
        if center is not None:
            row["beats_center"] = metrics.beats_center(scores, photo.mos, center)
            row["picks_center"] = metrics.picks_center(scores, center)
        rows.append(row)
    return EvalResult(name or type(scorer).__name__, pd.DataFrame(rows))


def compare(results: list[EvalResult]) -> pd.DataFrame:
    """One table: a row per scorer, a column per metric."""
    return pd.DataFrame([r.summary for r in results])
