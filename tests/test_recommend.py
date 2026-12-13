"""Photo preparation and the app's recommend() pipeline, with a fake scorer (no trained model needed)."""

import io

import numpy as np
import pytest
from PIL import Image

from cropcoach.imageprep import MAX_SIDE, open_upright, prepare, shrink
from cropcoach.recommend import crop_original, recommend


def noise_image(w, h, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8))


class AreaScorer:
    def score(self, image, boxes):
        return boxes[:, 2] * boxes[:, 3]


# ---- imageprep ----

def test_exif_rotation_applied():
    buf = io.BytesIO()
    im = noise_image(400, 300)
    exif = im.getexif()
    exif[0x0112] = 6  # stored landscape, display rotated 90 degrees
    im.save(buf, format="JPEG", exif=exif)
    assert open_upright(io.BytesIO(buf.getvalue())).size == (300, 400)


def test_shrink_only_shrinks():
    assert max(shrink(noise_image(3000, 2000)).size) == MAX_SIDE
    assert shrink(noise_image(500, 300)).size == (500, 300)


def test_prepare_png_with_alpha():
    buf = io.BytesIO()
    Image.new("RGBA", (200, 100), (10, 20, 30, 128)).save(buf, format="PNG")
    out = prepare(io.BytesIO(buf.getvalue()))
    assert out.mode == "RGB" and out.size == (200, 100)


# ---- recommend ----

def test_recommend_ranks_best_first_and_never_offers_full_photo():
    rec = recommend(noise_image(900, 600), AreaScorer())
    assert "full" not in rec.kinds and len(rec.boxes) == 19
    assert np.all(np.diff(rec.scores) <= 0)
    areas = rec.boxes[:, 2] * rec.boxes[:, 3]
    assert areas[0] == areas.max() and areas[0] < 900 * 600
    assert set(rec.kinds) <= {"center", "thirds", "grid"}


def test_box_maps_back_to_full_resolution():
    original = noise_image(3000, 2000)
    rec = recommend(original, AreaScorer())
    assert rec.image.size == (1024, 683) and rec.scale == pytest.approx(3000 / 1024)
    x, y, w, h = rec.box_in_original()
    bx, by, bw, bh = rec.best
    assert w == pytest.approx(bw * rec.scale, abs=2) and h == pytest.approx(bh * rec.scale, abs=2)
    assert x >= 0 and y >= 0 and x + w <= 3000 and y + h <= 2000
    assert crop_original(original, rec).size == (w, h)


def test_small_photo_not_scaled():
    rec = recommend(noise_image(640, 480), AreaScorer())
    assert rec.scale == 1.0 and tuple(rec.box_in_original()) == tuple(int(v) for v in rec.best)


def test_index_of_center():
    rec = recommend(noise_image(900, 600), AreaScorer())
    assert rec.kinds[rec.index_of("center")] == "center"
