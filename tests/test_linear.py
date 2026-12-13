"""Pairs, RankNet loss, handcrafted features and the linear ranker, on small made-up data."""

import numpy as np
import pytest
from PIL import Image

from cropcoach.features import FEATURE_NAMES, PhotoMaps, box_features
from cropcoach.models.linear import LinearRanker, RidgeScorer, pair_differences
from cropcoach.pairs import MIN_MOS_DIFF, ranknet_loss, sample_pairs, valid_pairs

# ---- pairs ----

def test_valid_pairs_threshold_and_direction():
    mos = np.array([1.0, 1 + 1 / 7, 1 + 2 / 7, 3.0])
    pairs = {tuple(p) for p in valid_pairs(mos)}
    # 1/7 apart: dropped; 2/7 apart: kept; better crop always first
    assert (1, 0) not in pairs and (2, 1) not in pairs
    assert (2, 0) in pairs and (3, 0) in pairs and (3, 1) in pairs and (3, 2) in pairs
    assert all(mos[i] - mos[j] >= MIN_MOS_DIFF for i, j in pairs)
    assert len(pairs) == 4


def test_ties_make_no_pairs():
    assert len(valid_pairs(np.array([2.0, 2.0, 2.0]))) == 0


def test_sample_pairs_subset_and_cap():
    mos = np.linspace(1, 5, 20)
    allp = {tuple(p) for p in valid_pairs(mos)}
    s = sample_pairs(mos, 15, np.random.default_rng(0))
    assert len(s) == 15 and {tuple(p) for p in s} <= allp
    assert len({tuple(p) for p in s}) == 15  # without replacement
    assert len(sample_pairs(mos, 10_000, np.random.default_rng(0))) == len(allp)


def test_ranknet_loss_known_values():
    assert ranknet_loss([0.0], [0.0]) == pytest.approx(np.log(2))
    assert ranknet_loss([10.0], [0.0]) == pytest.approx(np.log1p(np.exp(-10)))
    assert ranknet_loss([0.0], [1000.0]) == pytest.approx(1000.0)  # stable, no overflow


def test_ranknet_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    from cropcoach.pairs import ranknet_loss_torch
    a, b = np.array([0.3, -1.0, 2.0]), np.array([0.0, 0.5, -1.0])
    assert ranknet_loss_torch(torch.tensor(a), torch.tensor(b)).item() == pytest.approx(ranknet_loss(a, b))


# ---- features ----

def blob_image(w=400, h=300, cx=100, cy=150, r=30):
    rng = np.random.default_rng(0)
    img = rng.normal(110, 4, size=(h, w, 3))
    yy, xx = np.mgrid[:h, :w]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2] = [250, 30, 30]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def feats(image, boxes):
    F = box_features(PhotoMaps(image), np.array(boxes, dtype=float))
    return [dict(zip(FEATURE_NAMES, row)) for row in F]


def test_feature_shape_and_finite():
    image = blob_image()
    F = box_features(PhotoMaps(image), np.array([[0, 0, 400, 300], [10, 10, 200, 150], [390, 290, 10, 10]]))
    assert F.shape == (3, len(FEATURE_NAMES)) and np.isfinite(F).all()


def test_full_photo_features():
    f = feats(blob_image(), [[0, 0, 400, 300]])[0]
    assert f["area"] == pytest.approx(1.0)
    assert f["margin_min"] == 0 and f["sides_cut"] == 0
    assert f["sal_kept"] == pytest.approx(1.0) and f["blob_kept"] == pytest.approx(1.0)
    assert f["border_edge_max"] == 0 and f["border_sal_max"] == 0 and f["edge_out"] == 0


def test_crop_keeping_subject_vs_cutting_it():
    image = blob_image(cx=100, cy=150)
    keep, lose = feats(image, [[0, 50, 220, 200], [200, 50, 200, 200]])
    assert keep["sal_kept"] > lose["sal_kept"]
    assert keep["blob_kept"] > 0.9 and lose["blob_kept"] < 0.1
    assert keep["subject_inside"] == 1 and lose["subject_inside"] == 0


def striped_subject_image(w=400, h=300, cx=200, cy=150, r=40):
    """A textured subject (stripes): a border through it crosses many edges, like a real object."""
    rng = np.random.default_rng(0)
    img = rng.normal(110, 4, size=(h, w, 3))
    yy, xx = np.mgrid[:h, :w]
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    stripes = (yy // 4) % 2 == 0
    img[disc & stripes] = [250, 30, 30]
    img[disc & ~stripes] = [30, 30, 250]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def test_border_through_subject_detected():
    image = striped_subject_image(cx=200, cy=150)
    through, clear = feats(image, [[0, 0, 200, 300], [0, 0, 150, 300]])  # right border at x=200 cuts the disc
    assert through["border_sal_max"] > clear["border_sal_max"]
    assert through["border_edge_max"] > clear["border_edge_max"]


def test_margins_and_scale_invariance():
    small, big = blob_image(400, 300, 100, 150, 30), blob_image(800, 600, 200, 300, 60)
    a = feats(small, [[40, 30, 200, 150]])[0]
    b = feats(big, [[80, 60, 400, 300]])[0]
    assert a["margin_left"] == pytest.approx(0.1, abs=0.01) and a["margin_right"] == pytest.approx(0.4, abs=0.01)
    for k in ["area", "margin_left", "margin_top", "subject_center_dist", "sal_kept"]:
        assert a[k] == pytest.approx(b[k], abs=0.03), k


# ---- linear ranker ----

def synthetic_photos(n_photos=60, n_crops=15, d=4, seed=0):
    rng = np.random.default_rng(seed)
    true_w = np.array([2.0, -1.0, 0.0, 0.5])[:d]
    Z, M = [], []
    for _ in range(n_photos):
        X = rng.normal(size=(n_crops, d))
        Z.append(X)
        M.append(np.round((X @ true_w + rng.normal(0, 0.3, n_crops)) * 7) / 7)
    return Z, M, true_w


def test_pair_differences_balanced_and_signed():
    Z, M, _ = synthetic_photos()
    D, y = pair_differences(Z, M, 50, seed=0)
    assert 0.4 < y.mean() < 0.6
    assert D.shape == (len(y), 4)


def test_ranker_recovers_weight_direction():
    Z, M, true_w = synthetic_photos()
    D, y = pair_differences(Z, M, 100, seed=0)
    w = LinearRanker(C=1.0).fit_pairs(D, y).clf.coef_[0]
    cos = w @ true_w / (np.linalg.norm(w) * np.linalg.norm(true_w))
    assert cos > 0.98


def test_ranker_score_is_scaled_dot_product():
    Z, M, _ = synthetic_photos(d=4)
    m = LinearRanker(C=1.0).fit_scaler(np.vstack(Z))
    D, y = pair_differences([m.scaler.transform(X) for X in Z], M, 50)
    m.fit_pairs(D, y)
    X = Z[0]
    np.testing.assert_allclose(m.score_features(X), ((X - m.scaler.mean_) / m.scaler.scale_) @ m.clf.coef_[0])


def test_ridge_predicts_mos():
    Z, M, _ = synthetic_photos()
    r = RidgeScorer(alpha=1.0).fit_scaler(np.vstack(Z))
    r.fit(r.scaler.transform(np.vstack(Z)), np.concatenate(M))
    assert np.corrcoef(r.score_features(np.vstack(Z)), np.concatenate(M))[0, 1] > 0.95
