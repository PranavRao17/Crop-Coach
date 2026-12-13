"""Load GAICD photos with their rated candidate crops, and manage the photo-level split.

Boxes are always (x, y, width, height) in pixels everywhere in this project. GAICD stores them as
(y1, x1, y2, x2), so they are converted once, here, and nowhere else.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GAICD_ROOT = PROJECT_ROOT / "data" / "raw" / "gaicd" / "GAIC"
SPLITS_PATH = PROJECT_ROOT / "data" / "processed" / "splits.json"

# GAICD marks crops without a valid rating with this score.
SKIP_SCORE = -2

# Official GAICD folders we use. The authors' "test" folder (500 photos) is deliberately unused:
# all reported results come from our own test set.
GAICD_SPLITS = {"train": "train", "val": "val"}


@dataclass
class Photo:
    """One photo and its rated candidate crops."""

    photo_id: str
    image_path: Path
    width: int
    height: int
    boxes: np.ndarray  # (N, 4) float: x, y, width, height in pixels
    mos: np.ndarray  # (N,) float: mean opinion score of each crop
    center_index: int | None = None  # position of the center crop among boxes; None for GAICD
    full_index: int | None = None  # position of the uncropped photo (rated, never a model candidate); None for GAICD

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")


def read_annotation(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read one GAICD annotation file. Returns boxes as (x, y, w, h) and their MOS, without skipped crops."""
    rows = np.loadtxt(path, ndmin=2)
    rows = rows[rows[:, 4] != SKIP_SCORE]
    y1, x1, y2, x2 = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    return boxes, rows[:, 4]


def load_photo(photo_id: str, folder: str) -> Photo:
    image_path = GAICD_ROOT / "images" / folder / f"{photo_id}.jpg"
    boxes, mos = read_annotation(GAICD_ROOT / "annotations" / folder / f"{photo_id}.txt")
    with Image.open(image_path) as im:  # reads only the header, not the pixels
        width, height = im.size
    return Photo(photo_id, image_path, width, height, boxes, mos)


def make_splits(path: Path = SPLITS_PATH) -> dict[str, list[str]]:
    """Write the photo-level split (official GAICD train and val folders) to splits.json."""
    splits = {
        name: sorted(p.stem for p in (GAICD_ROOT / "annotations" / folder).glob("*.txt"))
        for name, folder in GAICD_SPLITS.items()
    }
    overlap = set(splits["train"]) & set(splits["val"])
    if overlap:
        raise ValueError(f"{len(overlap)} photos appear in both train and val")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=1))
    return splits


def load_split(name: str, path: Path = SPLITS_PATH) -> list[Photo]:
    """Load every photo in a split ("train" or "val"), as listed in splits.json."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/make_splits.py first.")
    photo_ids = json.loads(path.read_text())[name]
    return [load_photo(pid, GAICD_SPLITS[name]) for pid in photo_ids]
