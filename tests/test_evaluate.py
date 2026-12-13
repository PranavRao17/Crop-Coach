"""Metrics and evaluate() on tiny made-up examples where the answer is known by hand."""

from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from cropcoach import metrics
from cropcoach.evaluate import compare, evaluate
from cropcoach.models.reference import CenterScorer, RandomScorer

MOS = np.array([1.0, 2.0, 3.0, 5.0])  # crop 3 is best, crop 0 is worst


# ---- SRCC ----

def test_srcc_perfect_and_reversed():
    assert metrics.srcc([0.1, 0.2, 0.3, 0.9], MOS) == pytest.approx(1.0)
    assert metrics.srcc([4, 3, 2, 1], MOS) == pytest.approx(-1.0)


def test_srcc_depends_only_on_order():
    assert metrics.srcc([-100, 0, 0.5, 1e6], MOS) == pytest.approx(1.0)


def test_srcc_known_value():
    # ranks of scores 2,1,3,4 vs MOS ranks 1,2,3,4: d^2 = 1+1+0+0 = 2, rho = 1 - 6*2/(4*15) = 0.8
    assert metrics.srcc([2, 1, 3, 4], MOS) == pytest.approx(0.8)


def test_srcc_undefined_when_constant():
    assert np.isnan(metrics.srcc([1, 1, 1, 1], MOS))
    assert np.isnan(metrics.srcc([1, 2, 3, 4], [3, 3, 3, 3]))


# ---- top-1 quality ----

def test_top1_best_and_worst_pick():
    assert metrics.top1_quality([0, 0, 0, 1], MOS) == 1.0
    assert metrics.top1_quality([1, 0, 0, 0], MOS) == 0.0


def test_top1_middle_pick():
    # pick crop 2: (3 - 1) / (5 - 1) = 0.5
    assert metrics.top1_quality([0, 0, 9, 0], MOS) == pytest.approx(0.5)


def test_top1_tied_best_mos_counts_as_best():
    assert metrics.top1_quality([0, 1, 0], [2.0, 4.0, 4.0]) == 1.0


def test_top1_tied_scores_take_expected_value():
    # constant scorer: mean of normalized MOS = (0 + .25 + .5 + 1) / 4
    assert metrics.top1_quality([7, 7, 7, 7], MOS) == pytest.approx(0.4375)
    # two tied picks, crops 2 and 3: (0.5 + 1) / 2
    assert metrics.top1_quality([0, 0, 5, 5], MOS) == pytest.approx(0.75)


def test_top1_skipped_when_all_mos_equal():
    assert np.isnan(metrics.top1_quality([1, 2, 3], [3, 3, 3]))


def test_top1_independent_of_rating_scale():
    s = [0, 3, 1, 2]
    assert metrics.top1_quality(s, MOS) == pytest.approx(metrics.top1_quality(s, MOS * 10 + 7))


# ---- beats center / picks center ----

def test_beats_center():
    center = 1  # MOS 2.0
    assert metrics.beats_center([0, 0, 0, 1], MOS, center) == 1.0  # picks MOS 5
    assert metrics.beats_center([1, 0, 0, 0], MOS, center) == 0.0  # picks MOS 1
    assert metrics.beats_center([0, 1, 0, 0], MOS, center) == 0.5  # picks the center itself
    assert metrics.beats_center([0, 0, 1], [3.0, 4.0, 4.0], center) == 0.5  # equal MOS: tie


def test_beats_center_tied_picks():
    # picks crop 0 (loses) or crop 3 (wins) with equal chance
    assert metrics.beats_center([1, 0, 0, 1], MOS, 1) == 0.5


def test_picks_center():
    assert metrics.picks_center([0, 1, 0, 0], 1) == 1.0
    assert metrics.picks_center([0, 1, 1, 0], 1) == 0.5
    assert metrics.picks_center([1, 0, 0, 0], 1) == 0.0


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        metrics.srcc([1, 2, 3], MOS)
    with pytest.raises(ValueError):
        metrics.top1_quality([1, np.nan, 2, 3], MOS)


# ---- evaluate() ----

@dataclass
class FakePhoto:
    photo_id: str
    boxes: np.ndarray
    mos: np.ndarray
    center_index: int | None = None
    full_index: int | None = None
    size: tuple = (100, 80)

    def load_image(self):
        return Image.new("RGB", self.size, (int(self.mos.sum()) % 255, 0, 0))


class OracleScorer:
    """Cheats by looking up the MOS: must get SRCC 1 and top-1 quality 1."""

    def __init__(self, photos):
        self.lookup = {p.boxes.tobytes(): p.mos for p in photos}

    def score(self, image, boxes):
        return self.lookup[np.asarray(boxes, dtype=float).tobytes()]


def make_photos(with_center: bool):
    rng = np.random.default_rng(1)
    photos = []
    for i in range(5):
        boxes = np.array([[0, 0, 100, 80], [10, 8, 80, 64], [0, 0, 60, 60], [40, 20, 60, 60]], dtype=float)
        boxes[2:, 0] += i  # make each photo's boxes distinct for the oracle lookup
        mos = rng.permutation([1.0, 2.0, 3.5, 4.0])
        photos.append(FakePhoto(f"p{i}", boxes, mos, 1 if with_center else None))
    return photos


def test_oracle_scores_perfectly():
    photos = make_photos(with_center=True)
    res = evaluate(OracleScorer(photos), photos, name="oracle")
    assert len(res.per_photo) == 5
    assert res.summary["srcc"] == pytest.approx(1.0)
    assert res.summary["top1_quality"] == pytest.approx(1.0)
    expected_beats = np.mean([1.0 if p.mos.max() > p.mos[1] else 0.5 for p in photos])
    assert res.summary["beats_center"] == pytest.approx(expected_beats)


def test_center_scorer_picks_center_when_it_is_a_candidate():
    photos = make_photos(with_center=True)  # box 1 is exactly the center crop of a 100x80 image
    res = evaluate(CenterScorer(), photos)
    assert res.summary["picks_center"] == 1.0
    assert res.summary["beats_center"] == 0.5


def test_no_center_columns_for_gaicd_style_photos():
    res = evaluate(RandomScorer(), make_photos(with_center=False))
    assert "beats_center" not in res.per_photo
    assert set(res.summary.index) == {"srcc", "top1_quality", "n_photos"}


def test_random_scorer_reproducible():
    photos = make_photos(with_center=False)
    a = evaluate(RandomScorer(seed=3), photos).per_photo
    b = evaluate(RandomScorer(seed=3), photos).per_photo
    assert a.equals(b)


def test_wrong_number_of_scores_rejected():
    class Broken:
        def score(self, image, boxes):
            return np.zeros(len(boxes) - 1)

    with pytest.raises(ValueError):
        evaluate(Broken(), make_photos(with_center=False))


def test_compare_table():
    photos = make_photos(with_center=True)
    table = compare([evaluate(OracleScorer(photos), photos, "oracle"), evaluate(RandomScorer(), photos, "random")])
    assert list(table.index) == ["oracle", "random"]


# ---- the uncropped photo is rated but never a model candidate ----

class AreaScorer:
    """Prefers bigger boxes: would always pick the full photo if it were offered."""

    def score(self, image, boxes):
        return boxes[:, 2] * boxes[:, 3]


def photo_with_full(mos):
    boxes = np.array([[0, 0, 100, 80], [10, 8, 80, 64], [0, 0, 60, 60], [40, 20, 50, 50]], dtype=float)
    return FakePhoto("f", boxes, np.array(mos, dtype=float), center_index=1, full_index=0)


def test_full_photo_never_offered_to_scorer():
    seen = []

    class Spy:
        def score(self, image, boxes):
            seen.append(boxes.copy())
            return np.zeros(len(boxes))

    p = photo_with_full([5.0, 3.0, 2.0, 1.0])
    evaluate(Spy(), [p])
    assert len(seen[0]) == 3 and not any((b == [0, 0, 100, 80]).all() for b in seen[0])


def test_metrics_computed_over_crops_only():
    # full photo has the highest MOS, but it is not a candidate: the best crop is the center (3.0)
    p = photo_with_full([5.0, 3.0, 2.0, 1.0])
    res = evaluate(AreaScorer(), [p]).per_photo.iloc[0]  # area picks the center crop (80x64)
    assert res["n_candidates"] == 3
    assert res["top1_quality"] == 1.0  # best among the 3 crops
    assert res["srcc"] == pytest.approx(1.0)  # areas 5120 > 3600 > 2500 match MOS 3 > 2 > 1
    assert res["picks_center"] == 1.0 and res["beats_center"] == 0.5
    assert res["beats_original"] == 0.0  # the original (5.0) was better than any crop


def test_beats_original():
    assert evaluate(AreaScorer(), [photo_with_full([2.0, 4.0, 3.0, 1.0])]).summary["beats_original"] == 1.0
    assert evaluate(AreaScorer(), [photo_with_full([4.0, 4.0, 3.0, 1.0])]).summary["beats_original"] == 0.5


def test_center_index_remapped_when_full_is_after_it():
    boxes = np.array([[10, 8, 80, 64], [0, 0, 60, 60], [0, 0, 100, 80], [40, 20, 50, 50]], dtype=float)
    p = FakePhoto("g", boxes, np.array([3.0, 2.0, 5.0, 1.0]), center_index=0, full_index=2)
    res = evaluate(AreaScorer(), [p]).per_photo.iloc[0]
    assert res["picks_center"] == 1.0


def test_beats_mos():
    assert metrics.beats_mos([0, 1], [1.0, 3.0], 2.0) == 1.0
    assert metrics.beats_mos([0, 1], [1.0, 2.0], 2.0) == 0.5
    assert metrics.beats_mos([1, 0], [1.0, 3.0], 2.0) == 0.0


# ---- paired comparison ----

def test_paired_comparison():
    import pandas as pd
    from cropcoach.stats import paired_comparison
    ids = [f"p{i}" for i in range(30)]
    a = pd.DataFrame({"photo_id": ids, "srcc": np.linspace(0.5, 0.8, 30)})
    b = pd.DataFrame({"photo_id": ids[::-1], "srcc": (np.linspace(0.5, 0.8, 30) - 0.1)[::-1]})  # order differs
    r = paired_comparison(a, b, "srcc")
    assert r["n_photos"] == 30 and r["mean_diff"] == pytest.approx(0.1)
    assert r["a_better"] == 1.0 and r["ci_low"] == pytest.approx(0.1) and r["wilcoxon_p"] < 0.001
