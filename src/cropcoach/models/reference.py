"""Reference points (not "baselines"): a random ranker and the fixed center and rule-of-thirds rules.

The center and thirds scorers rank each candidate by its IoU with the rule's box. On our test set
that box is itself a candidate (IoU 1), so the rule picks exactly its own crop. On GAICD, whose
candidates come from GAICD's grid, it picks the candidate closest to the rule's crop, and orders the
rest by how close they are, so SRCC is meaningful too.
"""

from __future__ import annotations

import zlib

import numpy as np

from cropcoach.candidates import center_box, iou, thirds_box
from cropcoach.saliency import saliency_map, subject_point


class RandomScorer:
    """Uniform random scores. Seeded by (seed, image content), so it is reproducible per photo."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def score(self, image, boxes: np.ndarray) -> np.ndarray:
        photo_key = zlib.crc32(np.asarray(image.resize((16, 16))).tobytes())
        rng = np.random.default_rng([self.seed, photo_key])
        return rng.random(len(boxes))


class CenterScorer:
    """Prefers the crop closest to the center crop (centered, photo's aspect, 80% of each side)."""

    def score(self, image, boxes: np.ndarray) -> np.ndarray:
        return iou(np.array(center_box(*image.size), dtype=float), np.asarray(boxes, dtype=float))


class ThirdsScorer:
    """Prefers the crop closest to the rule-of-thirds crop (subject on a thirds intersection)."""

    def score(self, image, boxes: np.ndarray) -> np.ndarray:
        point = subject_point(saliency_map(image))
        return iou(np.array(thirds_box(*image.size, point), dtype=float), np.asarray(boxes, dtype=float))


class LargestScorer:
    """Prefers bigger crops (score = box area). Shows how much of a metric is explained by size alone:
    on GAICD the best-rated crop is often simply the largest one."""

    def score(self, image, boxes: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, dtype=float)
        return boxes[:, 2] * boxes[:, 3]
