"""Candidate crop generator: a fixed script, no ML.

For any photo it returns about 20 boxes (x, y, w, h) in integer pixels:
  - "full":   the whole photo (so "don't crop" is always an option)
  - "center": centered, same aspect ratio as the photo, 80% of each side
  - "thirds": same size as the center crop, shifted so the main subject (from classical saliency)
              sits on the nearest rule-of-thirds intersection
  - "grid":   a grid of aspect ratios x sizes x positions, filtered by limits, then picked greedily
              so the set is diverse (no near-duplicates) and mixes small, medium and large crops

The limits come from GAICD's rated crops (train split): they cover 50-84% of the photo, aspect
ratios 0.5-2.2, and the best-rated crops have an aspect ratio within about 0.64x-1.58x of the
photo's. We allow somewhat tighter crops (down to 40% of the area) because beginner photos often
have empty space to remove.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from cropcoach.saliency import saliency_map, subject_point

# Reference crops
CENTER_SCALE = 0.8  # side length of the center and thirds crops, relative to the photo

# Grid
ASPECT_RATIOS = (1.0, 4 / 5, 3 / 4, 2 / 3, 4 / 3, 3 / 2, 16 / 9)  # width / height; the photo's own is added
SCALES = (1.0, 0.9, 0.8, 0.7, 0.6)  # side length relative to the largest box of that aspect that fits
POSITIONS = (0.0, 0.5, 1.0)  # where the box sits within the free space, per axis

# Limits for grid boxes
MIN_AREA = 0.40  # fraction of the photo's area
MAX_AREA = 0.95  # bigger is a near-copy of the full photo, which is always included
MIN_ASPECT, MAX_ASPECT = 0.5, 2.2
MAX_ASPECT_CHANGE = 1.67  # box aspect may differ from the photo's by at most this factor (either way)

# Diversity
MAX_IOU = 0.85  # a grid box this similar to an already picked box is a near-duplicate
AREA_BANDS = (0.55, 0.70)  # grid picks rotate through areas 0.40-0.55, 0.55-0.70, 0.70-0.95
DEFAULT_N = 20


@dataclass
class Candidates:
    boxes: np.ndarray  # (N, 4) float: x, y, width, height in whole pixels
    kinds: list[str]  # "full", "center", "thirds" or "grid", one per box

    def index(self, kind: str) -> int:
        """Position of the (single) box of a given kind, e.g. the center crop."""
        return self.kinds.index(kind)

    def __len__(self) -> int:
        return len(self.kinds)

    def crops(self) -> "Candidates":
        """The candidates a model chooses among: everything except the uncropped photo.

        The full photo is kept in the set for human rating (to measure "beats original"), but models
        never score it: no training crop covers the whole photo (see cropcoach.evaluate).
        """
        keep = [i for i, k in enumerate(self.kinds) if k != "full"]
        return Candidates(self.boxes[keep], [self.kinds[i] for i in keep])


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Intersection over union of one (x, y, w, h) box with each row of boxes."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter
    return inter / union


def _snap(x: float, y: float, w: float, h: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Round a box to whole pixels and keep it inside the photo."""
    w, h = min(int(round(w)), width), min(int(round(h)), height)
    x = int(round(min(max(x, 0), width - w)))
    y = int(round(min(max(y, 0), height - h)))
    return x, y, w, h


def center_box(width: int, height: int) -> tuple[int, int, int, int]:
    w, h = width * CENTER_SCALE, height * CENTER_SCALE
    return _snap((width - w) / 2, (height - h) / 2, w, h, width, height)


def thirds_box(width: int, height: int, point: tuple[float, float]) -> tuple[int, int, int, int]:
    """Center-crop-sized box that puts `point` on the nearest reachable thirds intersection.

    Each of the 4 intersections is tried. The box is clamped to the photo, so the point may not land
    exactly on it; we keep the intersection that ends up closest to the point, and on a tie the one
    that moves the box least from the center.
    """
    w, h = width * CENTER_SCALE, height * CENTER_SCALE
    px, py = point
    cx, cy = (width - w) / 2, (height - h) / 2
    best, best_key = None, None
    for fx in (1 / 3, 2 / 3):
        for fy in (1 / 3, 2 / 3):
            x = min(max(px - fx * w, 0), width - w)
            y = min(max(py - fy * h, 0), height - h)
            miss = np.hypot(x + fx * w - px, y + fy * h - py)
            shift = np.hypot(x - cx, y - cy)
            key = (round(miss, 3), shift)
            if best_key is None or key < best_key:
                best, best_key = (x, y), key
    return _snap(best[0], best[1], w, h, width, height)


def grid_boxes(width: int, height: int) -> np.ndarray:
    """All grid boxes that pass the size and aspect limits, as (x, y, w, h)."""
    photo_aspect = width / height
    boxes = set()
    for aspect in sorted(set(ASPECT_RATIOS) | {photo_aspect}):
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            continue
        change = max(aspect / photo_aspect, photo_aspect / aspect)
        if change > MAX_ASPECT_CHANGE:
            continue
        fit_w = min(width, height * aspect)  # largest box of this aspect that fits
        for scale in SCALES:
            w, h = fit_w * scale, fit_w * scale / aspect
            if not (MIN_AREA <= w * h / (width * height) <= MAX_AREA):
                continue
            for fx in POSITIONS:
                for fy in POSITIONS:
                    boxes.add(_snap(fx * (width - w), fy * (height - h), w, h, width, height))
    return np.array(sorted(boxes), dtype=float).reshape(-1, 4)


def _pick_diverse(chosen: np.ndarray, pool: np.ndarray, k: int, width: int, height: int) -> np.ndarray:
    """Add up to k boxes from pool: diverse, and balanced across size bands.

    Picking purely "least similar first" favours small boxes (they overlap least with everything),
    so the pool is split into area bands and the bands take turns. Within a band, the box with the
    lowest max IoU to everything chosen so far is picked. Boxes above MAX_IOU are never picked.
    """
    if not len(pool):
        return np.empty((0, 4))
    area = pool[:, 2] * pool[:, 3] / (width * height)
    band = np.digitize(area, AREA_BANDS)
    max_iou = np.array([iou(b, chosen).max() for b in pool])
    picked = []
    while len(picked) < k:
        added = False
        for b in np.unique(band):
            if len(picked) == k:
                break
            options = np.where((band == b) & (max_iou <= MAX_IOU))[0]
            if not len(options):
                continue
            i = options[np.argmin(max_iou[options])]  # ties go to the earliest box: deterministic
            picked.append(pool[i])
            max_iou = np.maximum(max_iou, iou(pool[i], pool))
            max_iou[i] = np.inf
            added = True
        if not added:
            break
    return np.array(picked, dtype=float).reshape(-1, 4)


def generate_candidates(image: Image.Image, n: int = DEFAULT_N) -> Candidates:
    """Return up to n candidate boxes for a photo: full, center, thirds, then diverse grid boxes."""
    width, height = image.size
    point = subject_point(saliency_map(image))
    fixed = np.array([(0, 0, width, height), center_box(width, height), thirds_box(width, height, point)],
                     dtype=float)
    grid = _pick_diverse(fixed, grid_boxes(width, height), max(n - len(fixed), 0), width, height)
    return Candidates(np.vstack([fixed, grid]), ["full", "center", "thirds"] + ["grid"] * len(grid))
