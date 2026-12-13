"""ResNet preprocessing, model wiring and batching (CPU, random weights: no download, fast)."""

from dataclasses import dataclass

import numpy as np
import pytest
import torch
from PIL import Image

from cropcoach.models.resnet import SIZE, ResNetScorer, TwoStreamRanker, box_mask, letterbox, photo_tensors
from cropcoach.models.resnet_train import PhotoCropsDataset, collate


def gradient_image(w, h):
    a = np.zeros((h, w, 3), dtype=np.uint8)
    a[..., 0] = np.linspace(0, 255, w)[None, :]
    a[..., 1] = np.linspace(0, 255, h)[:, None]
    return Image.fromarray(a)


def test_letterbox_landscape_padding():
    t, scale, (ox, oy) = letterbox(gradient_image(400, 200))
    assert t.shape == (3, SIZE, SIZE)
    assert scale == pytest.approx(SIZE / 400) and ox == 0 and oy == (SIZE - 112) // 2
    assert torch.all(t[:, :oy] == 0) and torch.all(t[:, oy + 112:] == 0)  # padding = mean = 0
    assert t[:, oy:oy + 112].abs().sum() > 0


def test_box_mask_full_photo_matches_image_area():
    _, scale, off = letterbox(gradient_image(400, 200))
    m = box_mask((0, 0, 400, 200), scale, off)
    assert m.shape == (1, SIZE, SIZE) and m.sum() == SIZE * 112
    half = box_mask((0, 0, 200, 200), scale, off)
    assert half.sum().item() == pytest.approx(m.sum().item() / 2, rel=0.02)
    assert half[0, off[1] + 5, 5] == 1 and half[0, off[1] + 5, SIZE - 5] == 0


def test_photo_tensors_shapes():
    crops, ctx, masks = photo_tensors(gradient_image(300, 200), np.array([[0, 0, 300, 200], [10, 10, 100, 150]]))
    assert crops.shape == (2, 3, SIZE, SIZE) and ctx.shape == (3, SIZE, SIZE) and masks.shape == (2, 1, SIZE, SIZE)


def test_mask_channel_starts_at_zero_so_mask_has_no_effect():
    torch.manual_seed(0)
    model = TwoStreamRanker(pretrained=False).eval()
    assert torch.all(model.context_net.conv1.weight[:, 3] == 0)
    x = torch.randn(1, 3, 64, 64)
    a = model.context_net(torch.cat([x, torch.zeros(1, 1, 64, 64)], 1))
    b = model.context_net(torch.cat([x, torch.ones(1, 1, 64, 64)], 1))
    assert torch.allclose(a, b)


def test_mask_channel_receives_gradient():
    model = TwoStreamRanker(pretrained=False).train()
    c, ctx = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    m = torch.zeros(2, 1, 64, 64)
    m[0, :, :32] = 1
    s = model(c, ctx, m)
    (s[0] - s[1]).backward()
    assert model.context_net.conv1.weight.grad[:, 3].abs().sum() > 0


@dataclass
class FakePhoto:
    photo_id: str
    image: Image.Image
    boxes: np.ndarray
    mos: np.ndarray

    def load_image(self):
        return self.image


def test_flip_mirrors_boxes_consistently():
    image = gradient_image(300, 200)
    box = np.array([[20, 30, 100, 80]], dtype=float)
    flipped = image.transpose(0)
    fbox = box.copy()
    fbox[:, 0] = image.width - box[:, 0] - box[:, 2]
    a = np.asarray(image.crop((20, 30, 120, 110)).transpose(0))
    x, y, w, h = fbox[0].astype(int)
    b = np.asarray(flipped.crop((x, y, x + w, y + h)))
    assert np.array_equal(a, b)


def test_dataset_and_collate_pairs_stay_within_photo():
    rng = np.random.default_rng(0)
    photos = []
    for i in range(3):
        boxes = np.array([[0, 0, 100, 80], [10, 10, 60, 50], [20, 5, 70, 70], [5, 20, 80, 50]], dtype=float)
        photos.append(FakePhoto(str(i), gradient_image(120, 100), boxes, rng.permutation([1.0, 2.0, 3.0, 4.0])))
    ds = PhotoCropsDataset(photos, train=True, crops_per_photo=3)
    batch = collate([ds[i] for i in range(3)])
    assert batch["crops"].shape[0] == 9 and batch["context"].shape[0] == 9 and batch["counts"] == [3, 3, 3]
    photo_of = np.repeat(np.arange(3), 3)
    pairs = batch["pairs"].numpy()
    assert len(pairs) > 0
    assert np.all(photo_of[pairs[:, 0]] == photo_of[pairs[:, 1]])  # rule 6
    mos = batch["mos"].numpy()
    assert np.all(mos[pairs[:, 0]] - mos[pairs[:, 1]] >= 2 / 7 - 1e-6)  # better crop first, threshold kept


def test_eval_dataset_keeps_all_crops_in_order():
    p = FakePhoto("a", gradient_image(120, 100), np.array([[0, 0, 100, 80], [10, 10, 60, 50]], float),
                  np.array([1.0, 3.0]))
    crops, ctx, masks, mos, i = PhotoCropsDataset([p], train=False)[0]
    assert len(crops) == 2 and mos.tolist() == [1.0, 3.0] and i == 0


def test_scorer_returns_one_score_per_box():
    torch.manual_seed(0)
    scorer = ResNetScorer(TwoStreamRanker(pretrained=False), device=torch.device("cpu"))
    s = scorer.score(gradient_image(160, 120), np.array([[0, 0, 160, 120], [10, 10, 80, 60], [40, 20, 100, 90]]))
    assert s.shape == (3,) and np.isfinite(s).all()
