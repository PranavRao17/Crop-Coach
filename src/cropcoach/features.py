"""Handcrafted features of a crop, from inside the box and from what the box cuts away.

Both models see the whole photo plus the box (rule 5). For the linear ranker that means each
feature can use the full photo: e.g. "share of the photo's saliency kept" needs the parts outside.

Per photo, a few maps are computed once at WORK_SIDE px (grey level, saliency, edge strength,
sharpness) and turned into integral images, so the sum of any map over any box costs 4 lookups.
Then every candidate box gets one feature row.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from cropcoach.saliency import TOP_FRACTION, saliency_map

WORK_SIDE = 512  # maps are computed on a copy with this longest side
STRONG_EDGE_QUANTILE = 0.90  # "strong edge" = in the photo's top 10% of edge strength
BORDER_FRACTION = 0.02  # thickness of the strip along a box border, relative to the shorter side
EPS = 1e-8

FEATURE_NAMES = [
    # inside the box: size, shape, position
    "area", "log_aspect", "aspect_change", "center_dx", "center_dy", "center_dist",
    # inside the box: composition of the subject
    "subject_thirds_dist", "subject_center_dist", "sal_centroid_dx", "sal_centroid_dy",
    "sal_centroid_thirds_dist",
    # inside the box: content
    "edge_in", "sharp_in", "bright_in", "contrast_in",
    # what was cut: margins
    "margin_left", "margin_right", "margin_top", "margin_bottom", "margin_min",
    "margin_lr_asym", "margin_tb_asym", "sides_cut",
    # what was cut: saliency and edges
    "sal_kept", "sal_density_ratio", "blob_kept", "subject_inside", "edge_out",
    "border_edge_mean", "border_edge_max", "border_sal_mean", "border_sal_max",
]

THIRDS = np.array([(fx, fy) for fx in (1 / 3, 2 / 3) for fy in (1 / 3, 2 / 3)])


def _integral(a: np.ndarray) -> np.ndarray:
    return cv2.integral(a.astype(np.float64))  # shape (h+1, w+1)


def _box_sum(ii: np.ndarray, x1, y1, x2, y2) -> np.ndarray:
    """Sum of the map over [y1:y2, x1:x2] for arrays of integer box corners."""
    return ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]


class PhotoMaps:
    """Everything about one photo that the box features need, computed once."""

    def __init__(self, image: Image.Image):
        self.width, self.height = image.size
        scale = WORK_SIDE / max(image.size)
        small = image.convert("RGB")
        if scale < 1:
            small = small.resize((max(1, round(self.width * scale)), max(1, round(self.height * scale))),
                                 Image.BILINEAR)
        self.w, self.h = small.size
        self.sx, self.sy = self.w / self.width, self.h / self.height

        gray = np.asarray(small.convert("L"), dtype=np.float32) / 255.0
        smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
        edge = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
        sharp = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        sal = saliency_map(small)
        strong = (edge >= np.quantile(edge, STRONG_EDGE_QUANTILE)).astype(np.float32)
        blob = (sal >= np.quantile(sal, 1 - TOP_FRACTION)).astype(np.float32)

        ys, xs = np.mgrid[: self.h, : self.w].astype(np.float32)
        self.ii = {name: _integral(m) for name, m in {
            "gray": gray, "gray2": gray ** 2, "edge": edge, "sharp": sharp, "sal": sal,
            "sal_x": sal * xs, "sal_y": sal * ys, "strong": strong, "blob": blob}.items()}
        self.total = {k: float(v[-1, -1]) for k, v in self.ii.items()}
        n = self.w * self.h
        self.mean = {k: self.total[k] / n for k in ("gray", "edge", "sharp", "sal")}
        self.gray_std = float(np.sqrt(max(self.total["gray2"] / n - self.mean["gray"] ** 2, EPS)))
        # subject point: saliency-weighted centroid of the most salient pixels (same rule as the generator)
        bw = blob * sal
        self.subject = (float((bw * xs).sum() / (bw.sum() + EPS)), float((bw * ys).sum() / (bw.sum() + EPS)))
        self.t = max(2, round(BORDER_FRACTION * min(self.w, self.h)))


def box_features(maps: PhotoMaps, boxes: np.ndarray) -> np.ndarray:
    """Feature matrix (N, len(FEATURE_NAMES)) for (x, y, w, h) boxes in original-photo pixels."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    W, H = maps.w, maps.h
    x1 = np.clip(np.round(b[:, 0] * maps.sx), 0, W - 1).astype(int)
    y1 = np.clip(np.round(b[:, 1] * maps.sy), 0, H - 1).astype(int)
    x2 = np.clip(np.round((b[:, 0] + b[:, 2]) * maps.sx), x1 + 1, W).astype(int)
    y2 = np.clip(np.round((b[:, 1] + b[:, 3]) * maps.sy), y1 + 1, H).astype(int)
    bw, bh = (x2 - x1).astype(float), (y2 - y1).astype(float)
    area = bw * bh
    diag = np.hypot(bw, bh)
    ii, tot, mean = maps.ii, maps.total, maps.mean

    def inside(name):
        return _box_sum(ii[name], x1, y1, x2, y2)

    f = {}
    # size, shape, position
    f["area"] = area / (W * H)
    f["log_aspect"] = np.log(bw / bh)
    f["aspect_change"] = np.abs(f["log_aspect"] - np.log(W / H))
    f["center_dx"] = (x1 + bw / 2) / W - 0.5
    f["center_dy"] = (y1 + bh / 2) / H - 0.5
    f["center_dist"] = np.hypot(f["center_dx"], f["center_dy"])

    # subject placement, in box-relative coordinates (0-1 across the box)
    px, py = maps.subject
    u, v = (px - x1) / bw, (py - y1) / bh
    f["subject_thirds_dist"] = np.min(np.hypot(u[:, None] - THIRDS[:, 0], v[:, None] - THIRDS[:, 1]), axis=1)
    f["subject_center_dist"] = np.hypot(u - 0.5, v - 0.5)
    s_in = inside("sal")
    cu = (inside("sal_x") / (s_in + EPS) - x1) / bw
    cv = (inside("sal_y") / (s_in + EPS) - y1) / bh
    f["sal_centroid_dx"] = np.abs(cu - 0.5)
    f["sal_centroid_dy"] = np.abs(cv - 0.5)
    f["sal_centroid_thirds_dist"] = np.min(np.hypot(cu[:, None] - THIRDS[:, 0], cv[:, None] - THIRDS[:, 1]), axis=1)

    # content inside, relative to the whole photo
    f["edge_in"] = inside("edge") / area / (mean["edge"] + EPS)
    f["sharp_in"] = inside("sharp") / area / (mean["sharp"] + EPS)
    g_mean = inside("gray") / area
    f["bright_in"] = g_mean - mean["gray"]
    f["contrast_in"] = np.sqrt(np.clip(inside("gray2") / area - g_mean ** 2, EPS, None)) / maps.gray_std

    # margins (share of the photo's width or height cut away on each side)
    ml, mr, mt, mb = x1 / W, (W - x2) / W, y1 / H, (H - y2) / H
    f["margin_left"], f["margin_right"], f["margin_top"], f["margin_bottom"] = ml, mr, mt, mb
    f["margin_min"] = np.min([ml, mr, mt, mb], axis=0)
    f["margin_lr_asym"] = np.abs(ml - mr)
    f["margin_tb_asym"] = np.abs(mt - mb)

    # saliency and edges kept vs cut
    out_area = np.maximum(W * H - area, 1.0)
    f["sal_kept"] = s_in / (tot["sal"] + EPS)
    f["sal_density_ratio"] = (s_in / area) / (mean["sal"] + EPS)
    f["blob_kept"] = inside("blob") / (tot["blob"] + EPS)
    f["subject_inside"] = ((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)).astype(float)
    f["edge_out"] = np.where(area < W * H, (tot["edge"] - inside("edge")) / out_area / (mean["edge"] + EPS), 0.0)

    # borders that cut the photo: strong edges / saliency in a thin strip along each such side
    t, half = maps.t, maps.t // 2
    strips = [  # (cuts?, sx1, sy1, sx2, sy2) for left, right, top, bottom
        (x1 >= t, x1 - half, y1, x1 + half + 1, y2),
        (W - x2 >= t, x2 - half - 1, y1, x2 + half, y2),
        (y1 >= t, x1, y1 - half, x2, y1 + half + 1),
        (H - y2 >= t, x1, y2 - half - 1, x2, y2 + half),
    ]
    cut = np.stack([s[0] for s in strips], axis=1).astype(float)  # (N, 4)
    edge_d, sal_d = [], []
    for _, sx1, sy1, sx2, sy2 in strips:
        sx1, sx2 = np.clip(sx1, 0, W), np.clip(sx2, 0, W)
        sy1, sy2 = np.clip(sy1, 0, H), np.clip(sy2, 0, H)
        a = np.maximum((sx2 - sx1) * (sy2 - sy1), 1)
        edge_d.append(_box_sum(ii["strong"], sx1, sy1, sx2, sy2) / a)
        sal_d.append(_box_sum(ii["sal"], sx1, sy1, sx2, sy2) / a / (mean["sal"] + EPS))
    edge_d, sal_d = np.stack(edge_d, axis=1) * cut, np.stack(sal_d, axis=1) * cut
    n_cut = cut.sum(axis=1)
    f["sides_cut"] = n_cut / 4
    f["border_edge_mean"] = edge_d.sum(axis=1) / np.maximum(n_cut, 1)
    f["border_edge_max"] = edge_d.max(axis=1)
    f["border_sal_mean"] = sal_d.sum(axis=1) / np.maximum(n_cut, 1)
    f["border_sal_max"] = sal_d.max(axis=1)

    return np.stack([f[name] for name in FEATURE_NAMES], axis=1)


def extract(image: Image.Image, boxes: np.ndarray) -> np.ndarray:
    """Features for every box of one photo."""
    return box_features(PhotoMaps(image), boxes)
