"""Prepare our test photos for rating: upright, resized, EXIF removed, 20 fixed candidates each.

Put photos in data/raw/our_photos/ (JPEG or PNG; HEIC too if pillow-heif is installed), then run:
    python scripts/make_test_candidates.py

Safe to run again after adding photos: photos already in test_candidates.json are never changed,
because ratings refer to their boxes by position. Only new photos are added.
"""

import re

from PIL import Image, ImageOps

from cropcoach.candidates import generate_candidates
from cropcoach.ratings import (CANDIDATES_PATH, PHOTOS_DIR, TEST_IMAGES_DIR, CandidatePhoto, load_candidates,
                               save_candidates)

MAX_SIDE = 1024  # GAICD photos are at most 1024 px per side; keep ours on the same scale
EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

try:  # iPhone photos are HEIC by default
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False


def photo_id_for(path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", path.stem)


def prepare(path) -> Image.Image:
    """Open, rotate upright using the EXIF orientation, convert to RGB and shrink to MAX_SIDE."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)  # only ever shrinks
    return im


def main():
    existing = load_candidates()
    known = {p.photo_id for p in existing}
    files = sorted(f for f in PHOTOS_DIR.iterdir() if f.suffix.lower() in EXTENSIONS)
    if not files:
        print(f"No photos found in {PHOTOS_DIR}")
        return

    TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    added, seen = [], set()
    for f in files:
        pid = photo_id_for(f)
        if pid in seen:
            raise ValueError(f"Two photos map to the id {pid!r}; rename one of them")
        seen.add(pid)
        if pid in known:
            continue
        if f.suffix.lower() in {".heic", ".heif"} and not HEIC_OK:
            print(f"Skipping {f.name}: install pillow-heif for HEIC, or export it as JPEG")
            continue
        image = prepare(f)
        image.save(TEST_IMAGES_DIR / f"{pid}.jpg", quality=95)  # saved without EXIF (no GPS)
        cands = generate_candidates(image)
        added.append(CandidatePhoto(pid, f"{pid}.jpg", image.width, image.height,
                                    cands.boxes.astype(int).tolist(), cands.kinds))
        print(f"{pid}: {image.width}x{image.height}, {len(cands)} candidates")

    save_candidates(existing + added)
    total = len(existing) + len(added)
    print(f"\nAdded {len(added)} photos. {total} photos, {sum(len(p.boxes) for p in existing + added)} crops "
          f"in {CANDIDATES_PATH.relative_to(CANDIDATES_PATH.parents[2])}")


if __name__ == "__main__":
    main()
