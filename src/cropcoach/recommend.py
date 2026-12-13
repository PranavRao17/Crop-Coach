"""The app's pipeline: photo -> candidate crops (script) -> score each (model) -> best crop.

The uncropped photo is never a candidate (see cropcoach.evaluate): the app always suggests a crop
and shows it next to the original.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from cropcoach.candidates import generate_candidates
from cropcoach.imageprep import shrink


@dataclass
class Recommendation:
    image: Image.Image  # the working image the boxes refer to (at most 1024 px per side)
    boxes: np.ndarray  # (N, 4) candidate crops, x, y, w, h in working-image pixels, best first
    kinds: list[str]  # "center", "thirds" or "grid", same order as boxes
    scores: np.ndarray  # model score per box, highest first
    scale: float  # original size / working size, to map boxes back to the full-resolution photo

    @property
    def best(self) -> np.ndarray:
        return self.boxes[0]

    def box_in_original(self, i: int = 0) -> tuple[int, int, int, int]:
        """Box i in the full-resolution photo's pixels, clipped to the photo."""
        x, y, w, h = self.boxes[i] * self.scale
        W, H = round(self.image.width * self.scale), round(self.image.height * self.scale)
        x1, y1 = max(0, round(x)), max(0, round(y))
        x2, y2 = min(W, round(x + w)), min(H, round(y + h))
        return x1, y1, x2 - x1, y2 - y1

    def index_of(self, kind: str) -> int:
        """Rank (0 = best) of the candidate of a given kind, e.g. where the center crop placed."""
        return self.kinds.index(kind)


def recommend(original: Image.Image, scorer) -> Recommendation:
    """Score the candidate crops of an upright RGB photo (any size) and rank them, best first."""
    image = shrink(original)
    cands = generate_candidates(image).crops()
    scores = np.asarray(scorer.score(image, cands.boxes), dtype=float)
    order = np.argsort(-scores, kind="stable")
    return Recommendation(image, cands.boxes[order], [cands.kinds[i] for i in order], scores[order],
                          original.width / image.width)


def crop_original(original: Image.Image, rec: Recommendation, i: int = 0) -> Image.Image:
    """Cut candidate i out of the full-resolution photo."""
    x, y, w, h = rec.box_in_original(i)
    return original.crop((x, y, x + w, y + h))
