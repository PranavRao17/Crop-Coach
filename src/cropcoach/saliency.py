"""Classical (non-learned) saliency: where the eye is likely drawn in a photo.

Used by the candidate generator (to place the rule-of-thirds crop) and by the handcrafted features
of the linear ranker (saliency kept vs cut off). Spectral residual (Hou and Zhang, CVPR 2007) is a
fixed image filter with no training, so the candidate generator stays free of ML.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

# Saliency is computed on a small copy: spectral residual is designed for ~64 px images, and the
# result is a coarse "where is the subject" map, not a pixel-exact mask.
WORK_SIZE = 128
# Share of the most salient pixels used to find the subject point.
TOP_FRACTION = 0.05


def saliency_map(image: Image.Image) -> np.ndarray:
    """Return a saliency map with the image's size (height, width), scaled to 0-1."""
    width, height = image.size
    small = np.asarray(image.convert("RGB").resize((WORK_SIZE, WORK_SIZE), Image.BILINEAR))
    detector = cv2.saliency.StaticSaliencySpectralResidual_create()
    ok, sal = detector.computeSaliency(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("OpenCV saliency failed")
    sal = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), sigmaX=3)
    sal = cv2.resize(sal, (width, height), interpolation=cv2.INTER_LINEAR)
    sal -= sal.min()
    peak = sal.max()
    return sal / peak if peak > 0 else np.full_like(sal, 1.0)


def subject_point(sal: np.ndarray) -> tuple[float, float]:
    """The (x, y) centroid of the most salient pixels: a rough location of the main subject."""
    threshold = np.quantile(sal, 1 - TOP_FRACTION)
    ys, xs = np.nonzero(sal >= threshold)
    weights = sal[ys, xs]
    return float(np.average(xs, weights=weights)), float(np.average(ys, weights=weights))
