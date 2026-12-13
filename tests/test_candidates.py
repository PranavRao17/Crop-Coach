"""Tests for the candidate generator, on synthetic images (no GAICD needed)."""

import numpy as np
import pytest
from PIL import Image

from cropcoach import candidates as cand
from cropcoach.candidates import generate_candidates, iou, thirds_box


def blob_image(width, height, cx, cy, radius=None):
    """Grey noise with one bright disc at (cx, cy): an obvious subject for saliency."""
    rng = np.random.default_rng(0)
    img = rng.normal(100, 5, size=(height, width, 3))
    radius = radius or min(width, height) // 12
    yy, xx = np.mgrid[:height, :width]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2] = [255, 40, 40]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


SIZES = [(1024, 683), (683, 1024), (800, 800), (1024, 400), (300, 200)]


@pytest.mark.parametrize("width,height", SIZES)
def test_boxes_valid_and_labelled(width, height):
    c = generate_candidates(blob_image(width, height, width // 3, height // 2))
    b = c.boxes
    assert len(c) == cand.DEFAULT_N
    assert c.kinds[:3] == ["full", "center", "thirds"] and set(c.kinds[3:]) == {"grid"}
    assert np.all(b == np.round(b)), "boxes must be whole pixels"
    assert np.all(b[:, :2] >= 0) and np.all(b[:, 2:] > 0)
    assert np.all(b[:, 0] + b[:, 2] <= width) and np.all(b[:, 1] + b[:, 3] <= height)
    assert tuple(b[c.index("full")]) == (0, 0, width, height)


@pytest.mark.parametrize("width,height", SIZES)
def test_grid_limits_and_no_near_duplicates(width, height):
    c = generate_candidates(blob_image(width, height, width // 2, height // 2))
    grid = c.boxes[3:]
    area = grid[:, 2] * grid[:, 3] / (width * height)
    aspect = grid[:, 2] / grid[:, 3]
    change = np.maximum(aspect / (width / height), (width / height) / aspect)
    tol = 0.02  # rounding to whole pixels
    assert np.all(area >= cand.MIN_AREA - tol) and np.all(area <= cand.MAX_AREA + tol)
    assert np.all(aspect >= cand.MIN_ASPECT - tol) and np.all(aspect <= cand.MAX_ASPECT + tol)
    assert np.all(change <= cand.MAX_ASPECT_CHANGE + tol)
    others = c.boxes[1:]  # every grid box vs center, thirds and the other grid boxes
    for i, box in enumerate(grid):
        overlaps = np.delete(iou(box, others), i + 2)
        assert overlaps.max() <= cand.MAX_IOU


def test_grid_mixes_sizes():
    width, height = 1024, 683
    c = generate_candidates(blob_image(width, height, 500, 300))
    area = c.boxes[3:, 2] * c.boxes[3:, 3] / (width * height)
    bands = np.digitize(area, cand.AREA_BANDS)
    assert set(bands) == {0, 1, 2}, "small, medium and large crops should all appear"


def test_deterministic():
    img = blob_image(900, 600, 300, 200)
    a, b = generate_candidates(img), generate_candidates(img)
    assert np.array_equal(a.boxes, b.boxes) and a.kinds == b.kinds


def test_center_box_is_centered_with_photo_aspect():
    x, y, w, h = cand.center_box(1000, 600)
    assert (w, h) == (800, 480) and (x, y) == (100, 60)


def test_thirds_box_puts_point_on_intersection():
    # Plenty of room: a point at (400, 250) can sit exactly on the box's upper-left intersection.
    x, y, w, h = thirds_box(1000, 600, (400, 250))
    assert (w, h) == (800, 480)
    corners = [(x + fx * w, y + fy * h) for fx in (1 / 3, 2 / 3) for fy in (1 / 3, 2 / 3)]
    assert min(np.hypot(cx - 400, cy - 250) for cx, cy in corners) < 1.5


def test_thirds_box_stays_inside_when_point_at_edge():
    x, y, w, h = thirds_box(1000, 600, (5, 5))
    assert (x, y) == (0, 0) and x + w <= 1000 and y + h <= 600


def test_thirds_crop_follows_salient_subject():
    # Subject in the far left: the thirds crop should shift left of the center crop.
    width, height = 1200, 800
    c = generate_candidates(blob_image(width, height, 250, 400, radius=80))
    assert c.boxes[c.index("thirds")][0] < c.boxes[c.index("center")][0]


def test_iou_known_values():
    a = np.array([0, 0, 10, 10.0])
    boxes = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]], dtype=float)
    np.testing.assert_allclose(iou(a, boxes), [1.0, 50 / 150, 0.0])


def test_crops_drops_only_the_full_photo():
    c = generate_candidates(blob_image(900, 600, 300, 300))
    k = c.crops()
    assert len(k) == len(c) - 1 and "full" not in k.kinds
    assert k.kinds[:2] == ["center", "thirds"]
    np.testing.assert_array_equal(k.boxes, c.boxes[1:])
