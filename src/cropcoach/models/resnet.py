"""Proposed model: a fine-tuned two-stream ResNet-18 that scores one crop of a photo.

Same input as the linear ranker (rule 5): the whole photo plus the box.
  - Crop stream: the crop itself, letterboxed into SIZE x SIZE (scaled to fit, padded), so its aspect
    ratio and framing are kept rather than stretched.
  - Context stream: the whole photo, letterboxed the same way, with a 4th channel that is 1 inside the
    box and 0 outside, so the network can see what was kept and what was cut. The 4th channel's
    first-layer weights start at zero: at initialization the stream is exactly the pretrained ResNet.
The two 512-d feature vectors are concatenated and a small MLP gives one score (higher = better crop).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import normalize, to_tensor

SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics, as the weights expect


# ---- preprocessing ----

def letterbox(image: Image.Image, size: int = SIZE) -> tuple[torch.Tensor, float, tuple[int, int]]:
    """Scale to fit in size x size and pad to a square. Padding is the ImageNet mean (0 after normalizing).

    Returns the (3, size, size) tensor, the scale factor, and the (x, y) offset of the image inside it.
    """
    w, h = image.size
    scale = size / max(w, h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    t = normalize(to_tensor(image.resize((rw, rh), Image.BILINEAR)), MEAN, STD)
    out = torch.zeros(3, size, size)
    ox, oy = (size - rw) // 2, (size - rh) // 2
    out[:, oy:oy + rh, ox:ox + rw] = t
    return out, scale, (ox, oy)


def box_mask(box, scale: float, offset: tuple[int, int], size: int = SIZE) -> torch.Tensor:
    """(1, size, size) mask: 1 inside the box (mapped into the letterboxed photo), 0 elsewhere."""
    x, y, w, h = box
    x1 = int(round(offset[0] + x * scale))
    y1 = int(round(offset[1] + y * scale))
    x2 = max(x1 + 1, int(round(offset[0] + (x + w) * scale)))
    y2 = max(y1 + 1, int(round(offset[1] + (y + h) * scale)))
    m = torch.zeros(1, size, size)
    m[:, y1:y2, x1:x2] = 1.0
    return m


def photo_tensors(image: Image.Image, boxes: np.ndarray, size: int = SIZE):
    """Network inputs for every box of one photo: crops (N,3,S,S), context (3,S,S), masks (N,1,S,S)."""
    context, scale, offset = letterbox(image, size)
    crops, masks = [], []
    for x, y, w, h in np.asarray(boxes, dtype=float):
        crop = image.crop((int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))))
        crops.append(letterbox(crop, size)[0])
        masks.append(box_mask((x, y, w, h), scale, offset, size))
    return torch.stack(crops), context, torch.stack(masks)


# ---- model ----

def _backbone(in_channels: int, pretrained: bool) -> nn.Module:
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if in_channels != 3:
        old = net.conv1
        new = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :3] = old.weight  # extra channels start at zero
        net.conv1 = new
    net.fc = nn.Identity()
    return net


class TwoStreamRanker(nn.Module):
    def __init__(self, pretrained: bool = True, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.crop_net = _backbone(3, pretrained)
        self.context_net = _backbone(4, pretrained)
        self.head = nn.Sequential(nn.Linear(1024, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def backbones(self) -> list[nn.Module]:
        return [self.crop_net, self.context_net]

    def forward(self, crops: torch.Tensor, context: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """crops (B,3,S,S), context (B,3,S,S) (the photo, repeated per crop), masks (B,1,S,S) -> scores (B,)."""
        f = torch.cat([self.crop_net(crops), self.context_net(torch.cat([context, masks], dim=1))], dim=1)
        return self.head(f).squeeze(1)


def default_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def score_tensors(model: TwoStreamRanker, crops, context, masks, device, batch_size: int = 128) -> np.ndarray:
    """Scores for one photo's crops, in batches. The model must be in eval mode."""
    out = []
    for i in range(0, len(crops), batch_size):
        c = crops[i:i + batch_size].to(device)
        m = masks[i:i + batch_size].to(device)
        ctx = context.to(device).unsqueeze(0).expand(len(c), -1, -1, -1)
        out.append(model(c, ctx, m).float().cpu())
    return torch.cat(out).numpy()


class ResNetScorer:
    """score(image, boxes) wrapper around a trained TwoStreamRanker, like every other scorer."""

    def __init__(self, model: TwoStreamRanker, device: torch.device | None = None):
        self.device = device or default_device()
        self.model = model.to(self.device).eval()

    def score(self, image: Image.Image, boxes: np.ndarray) -> np.ndarray:
        crops, context, masks = photo_tensors(image.convert("RGB"), boxes)
        return score_tensors(self.model, crops, context, masks, self.device)

    @classmethod
    def load(cls, path: Path, device: torch.device | None = None) -> "ResNetScorer":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = TwoStreamRanker(pretrained=False, **ckpt.get("model_kwargs", {}))
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, device)
