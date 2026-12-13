"""Our test set: candidate storage, human ratings, ground truth (MOS) and rater agreement.

Files (all under data/, never committed):
  data/raw/our_photos/                 the original photos, as taken
  data/processed/test_images/<id>.jpg  upright, max 1024 px per side, EXIF (incl. GPS) removed
  data/processed/test_candidates.json  the fixed candidate boxes per photo. Never regenerated once
                                       ratings exist: ratings refer to boxes by their position.
  data/ratings/<rater>.csv             one file per rater: rater, photo_id, crop_index, rating, timestamp

The test set is used once, at the end (rule 3). Nothing here is used for training or tuning.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cropcoach import metrics
from cropcoach.data import PROJECT_ROOT, Photo

PHOTOS_DIR = PROJECT_ROOT / "data" / "raw" / "our_photos"
TEST_IMAGES_DIR = PROJECT_ROOT / "data" / "processed" / "test_images"
CANDIDATES_PATH = PROJECT_ROOT / "data" / "processed" / "test_candidates.json"
RATINGS_DIR = PROJECT_ROOT / "data" / "ratings"

MIN_RATINGS = 4  # every crop needs at least this many ratings (step 5 "done when")
RATING_COLUMNS = ["rater", "photo_id", "crop_index", "rating", "timestamp"]


# ---- candidates ----

@dataclass
class CandidatePhoto:
    photo_id: str
    image: str  # file name inside TEST_IMAGES_DIR
    width: int
    height: int
    boxes: list[list[int]]  # x, y, w, h
    kinds: list[str]


def load_candidates(path: Path = CANDIDATES_PATH) -> list[CandidatePhoto]:
    if not path.exists():
        return []
    return [CandidatePhoto(**p) for p in json.loads(path.read_text())["photos"]]


def save_candidates(photos: list[CandidatePhoto], path: Path = CANDIDATES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"photos": [p.__dict__ for p in photos]}, indent=1))


# ---- ratings ----

def clean_rater_id(raw: str) -> str:
    """Letters, digits, - and _ only, so it is a safe file name. Empty if nothing usable."""
    return re.sub(r"[^A-Za-z0-9_-]", "", raw.strip())[:32]


def rater_file(rater: str, ratings_dir: Path = RATINGS_DIR) -> Path:
    return ratings_dir / f"{rater}.csv"


def append_rating(rater: str, photo_id: str, crop_index: int, rating: int,
                  ratings_dir: Path = RATINGS_DIR) -> None:
    if rating not in (1, 2, 3, 4, 5):
        raise ValueError(f"rating must be 1-5, got {rating}")
    path = rater_file(rater, ratings_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(RATING_COLUMNS)
        w.writerow([rater, photo_id, crop_index, rating, datetime.now(timezone.utc).isoformat()])


def undo_last_rating(rater: str, ratings_dir: Path = RATINGS_DIR) -> bool:
    """Remove the rater's most recent rating. Returns False if there was nothing to undo."""
    path = rater_file(rater, ratings_dir)
    if not path.exists():
        return False
    lines = path.read_text().splitlines(keepends=True)
    if len(lines) <= 1:
        return False
    path.write_text("".join(lines[:-1]))
    return True


def load_ratings(ratings_dir: Path = RATINGS_DIR) -> pd.DataFrame:
    """All ratings from every rater file. If a rater rated a crop twice, the latest rating counts."""
    files = sorted(ratings_dir.glob("*.csv"))
    frames = [pd.read_csv(f, dtype={"rater": str, "photo_id": str}) for f in files if f.stat().st_size > 0]
    if not frames:
        return pd.DataFrame(columns=RATING_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp").drop_duplicates(["rater", "photo_id", "crop_index"], keep="last")
    return df.reset_index(drop=True)


def rating_matrix(ratings: pd.DataFrame, photo: CandidatePhoto) -> pd.DataFrame:
    """Rows = crops of one photo (0..N-1), columns = raters, NaN where a rater hasn't rated a crop."""
    sub = ratings[ratings["photo_id"] == photo.photo_id]
    m = sub.pivot(index="crop_index", columns="rater", values="rating")
    return m.reindex(range(len(photo.boxes)))


# ---- progress and ground truth ----

def progress(candidates: list[CandidatePhoto], ratings: pd.DataFrame, min_ratings: int = MIN_RATINGS) -> pd.DataFrame:
    """One row per photo: how many ratings its least-rated crop has, and whether it is complete."""
    rows = []
    for p in candidates:
        counts = rating_matrix(ratings, p).notna().sum(axis=1)
        rows.append({"photo_id": p.photo_id, "n_crops": len(p.boxes),
                     "min_ratings": int(counts.min()), "complete": bool(counts.min() >= min_ratings)})
    return pd.DataFrame(rows)


def load_test_set(min_ratings: int = MIN_RATINGS, ratings_dir: Path = RATINGS_DIR,
                  candidates_path: Path = CANDIDATES_PATH, images_dir: Path = TEST_IMAGES_DIR) -> list[Photo]:
    """Our test photos as Photo objects (MOS = mean rating, center_index and full_index set), for evaluate().

    Only photos where every crop has at least min_ratings ratings are included.
    """
    ratings = load_ratings(ratings_dir)
    photos = []
    for p in load_candidates(candidates_path):
        m = rating_matrix(ratings, p)
        if m.notna().sum(axis=1).min() < min_ratings:
            continue
        photos.append(Photo(p.photo_id, images_dir / p.image, p.width, p.height,
                            np.array(p.boxes, dtype=float), m.mean(axis=1).to_numpy(),
                            center_index=p.kinds.index("center"), full_index=p.kinds.index("full")))
    return photos


# ---- rater agreement (the ceiling) ----

def leave_one_out_agreement(matrix: pd.DataFrame) -> pd.DataFrame:
    """Score each rater against the mean of the other raters on one photo.

    Uses the same metrics as the models: the rater's ratings play the role of predicted scores and
    the others' mean plays the role of MOS. Only raters who rated every crop, and photos with at
    least 2 such raters, are used. Returns one row per rater.

    Note: the reference is the mean of k-1 raters while models are compared with the mean of all k,
    so this slightly understates the true ceiling.
    """
    full = matrix.dropna(axis=1)
    rows = []
    if full.shape[1] < 2:
        return pd.DataFrame(columns=["rater", "srcc", "top1_quality"])
    for rater in full.columns:
        own = full[rater].to_numpy(dtype=float)
        others = full.drop(columns=rater).mean(axis=1).to_numpy()
        # A rater who gave every crop the same rating has no SRCC; top-1 is then the expected value.
        rows.append({"rater": rater, "srcc": metrics.srcc(own, others) if np.ptp(own) else np.nan,
                     "top1_quality": metrics.top1_quality(own, others)})
    return pd.DataFrame(rows)


def agreement(candidates: list[CandidatePhoto], ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rater agreement on our test set.

    Returns (per_photo, per_rater). per_photo has the mean leave-one-out SRCC and top-1 quality over
    the raters of each photo: average its columns for the ceiling. per_rater averages each rater
    over photos, to spot a rater who disagrees with everyone (e.g. clicked at random).
    """
    per_rater_rows, per_photo_rows = [], []
    for p in candidates:
        loo = leave_one_out_agreement(rating_matrix(ratings, p))
        if loo.empty:
            continue
        per_photo_rows.append({"photo_id": p.photo_id, "n_raters": len(loo),
                               "srcc": loo["srcc"].mean(), "top1_quality": loo["top1_quality"].mean()})
        per_rater_rows.append(loo.assign(photo_id=p.photo_id))
    per_photo = pd.DataFrame(per_photo_rows, columns=["photo_id", "n_raters", "srcc", "top1_quality"])
    if not per_rater_rows:
        return per_photo, pd.DataFrame(columns=["rater", "srcc", "top1_quality", "n_photos"])
    allr = pd.concat(per_rater_rows)
    per_rater = allr.groupby("rater").agg(srcc=("srcc", "mean"), top1_quality=("top1_quality", "mean"),
                                          n_photos=("photo_id", "count")).reset_index()
    return per_photo, per_rater
