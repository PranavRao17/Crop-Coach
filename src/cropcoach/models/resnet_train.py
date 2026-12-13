"""Training loop for the two-stream ResNet ranker (step 7).

Batches are grouped by photo (rule 6: pairs only within a photo). Each epoch, every training photo
contributes `crops_per_photo` random crops; the loss is the RankNet loss over every valid pair among
them (cropcoach.pairs.valid_pairs, same 2/7 threshold as the linear ranker, rule 5).

Schedule: `head_epochs` with the backbones frozen (only the head learns), then `epochs` with
everything unfrozen (backbone lr lower than head lr, cosine decay). Val SRCC after every epoch; the
best epoch's weights are kept (choosing the epoch is tuning on val, allowed by rule 3).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ColorJitter

from cropcoach.evaluate import evaluate_scores
from cropcoach.models.resnet import TwoStreamRanker, default_device, photo_tensors
from cropcoach.pairs import ranknet_loss_torch, valid_pairs


@dataclass
class TrainConfig:
    head_epochs: int = 1
    epochs: int = 7
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    crops_per_photo: int = 24
    photos_per_batch: int = 4
    workers: int = 6
    seed: int = 0
    flip: bool = True
    jitter: float = 0.2  # brightness, contrast and saturation strength (hue: a tenth of it)


class PhotoCropsDataset(Dataset):
    """One item = one photo: its letterboxed context, a set of its crops, their masks and MOS.

    train=True: a random subset of crops, random horizontal flip and colour jitter. Both are applied
    to the whole photo before cutting crops, so the crop and context streams stay consistent, and
    neither changes the composition (a mirrored crop is framed just as well).
    train=False: all crops, no augmentation.
    """

    def __init__(self, photos, train: bool, crops_per_photo: int = 24, flip: bool = True, jitter: float = 0.2):
        self.photos, self.train, self.k, self.flip = photos, train, crops_per_photo, flip
        self.jitter = ColorJitter(jitter, jitter, jitter, jitter / 10) if jitter > 0 else None

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, i):
        p = self.photos[i]
        image, boxes, mos = p.load_image(), np.asarray(p.boxes, dtype=float), np.asarray(p.mos, dtype=float)
        if self.train:
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))  # per-worker torch seed
            idx = np.sort(rng.choice(len(boxes), size=min(self.k, len(boxes)), replace=False))
            boxes, mos = boxes[idx], mos[idx]
            if self.flip and rng.random() < 0.5:
                image = image.transpose(0)  # Image.FLIP_LEFT_RIGHT
                boxes = boxes.copy()
                boxes[:, 0] = image.width - boxes[:, 0] - boxes[:, 2]
            if self.jitter is not None:
                image = self.jitter(image)
        crops, context, masks = photo_tensors(image, boxes)
        return crops, context, masks, torch.tensor(mos, dtype=torch.float32), i


def collate(items):
    """Concatenate photos; repeat each photo's context per crop; pair indices offset into the batch."""
    crops, contexts, masks, pairs, mos_all, photo_idx, counts = [], [], [], [], [], [], []
    offset = 0
    for c, ctx, m, mos, i in items:
        n = len(c)
        crops.append(c)
        contexts.append(ctx.unsqueeze(0).expand(n, -1, -1, -1))
        masks.append(m)
        pairs.append(torch.as_tensor(valid_pairs(mos.numpy()), dtype=torch.long) + offset)
        mos_all.append(mos)
        photo_idx.append(i)
        counts.append(n)
        offset += n
    return {"crops": torch.cat(crops), "context": torch.cat(contexts), "masks": torch.cat(masks),
            "pairs": torch.cat(pairs), "mos": torch.cat(mos_all), "photo_idx": photo_idx, "counts": counts}


def set_trainable(model: TwoStreamRanker, backbones: bool):
    for net in model.backbones():
        for prm in net.parameters():
            prm.requires_grad = backbones


def train_mode(model: TwoStreamRanker, backbones: bool):
    """Frozen backbones also keep their BatchNorm statistics fixed (eval mode)."""
    model.train()
    if not backbones:
        for net in model.backbones():
            net.eval()


@torch.no_grad()
def predict(model, loader, device) -> list[np.ndarray]:
    """Scores for every crop of every photo in an eval loader (batch = photos), in photo order."""
    model.eval()
    out = {}
    for b in loader:
        s = model(b["crops"].to(device), b["context"].to(device), b["masks"].to(device)).float().cpu().numpy()
        for i, chunk in zip(b["photo_idx"], np.split(s, np.cumsum(b["counts"])[:-1])):
            out[i] = chunk
    return [out[i] for i in range(len(out))]


def train(train_photos, val_photos, cfg: TrainConfig, out_path: Path, log=print) -> pd.DataFrame:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = default_device()
    model = TwoStreamRanker(pretrained=True).to(device)

    train_ds = PhotoCropsDataset(train_photos, True, cfg.crops_per_photo, cfg.flip, cfg.jitter)
    loader_kw = dict(num_workers=cfg.workers, persistent_workers=cfg.workers > 0, collate_fn=collate)
    train_dl = DataLoader(train_ds, batch_size=cfg.photos_per_batch, shuffle=True, drop_last=True,
                          generator=torch.Generator().manual_seed(cfg.seed), **loader_kw)
    val_dl = DataLoader(PhotoCropsDataset(val_photos, False), batch_size=1, shuffle=False, **loader_kw)

    history, best = [], -math.inf
    total_epochs = cfg.head_epochs + cfg.epochs
    stage2_steps = cfg.epochs * len(train_dl)
    opt = sched = None
    for epoch in range(1, total_epochs + 1):
        unfrozen = epoch > cfg.head_epochs
        if epoch == 1 or epoch == cfg.head_epochs + 1:  # (re)build the optimizer at each stage
            set_trainable(model, unfrozen)
            if unfrozen:
                groups = [{"params": [p for n in model.backbones() for p in n.parameters()], "lr": cfg.lr_backbone},
                          {"params": model.head.parameters(), "lr": cfg.lr_head}]
                opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
                sched = torch.optim.lr_scheduler.LambdaLR(
                    opt, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, stage2_steps) / stage2_steps)))
            else:
                opt = torch.optim.AdamW(model.head.parameters(), lr=cfg.lr_head, weight_decay=cfg.weight_decay)
                sched = None
        train_mode(model, unfrozen)

        t0, losses, n_pairs = time.time(), [], 0
        for step, b in enumerate(train_dl, 1):
            s = model(b["crops"].to(device), b["context"].to(device), b["masks"].to(device))
            pr = b["pairs"].to(device)
            loss = ranknet_loss_torch(s[pr[:, 0]], s[pr[:, 1]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            losses.append(loss.item())
            n_pairs += len(pr)
            if step % 100 == 0:
                log(f"  epoch {epoch} step {step}/{len(train_dl)} loss {np.mean(losses[-100:]):.4f} "
                    f"({(time.time() - t0) / step:.2f} s/step)")

        val_scores = predict(model, val_dl, device)
        summary = evaluate_scores(val_photos, val_scores, f"epoch {epoch}").summary
        row = {"epoch": epoch, "stage": "all" if unfrozen else "head", "train_loss": float(np.mean(losses)),
               "pairs_per_photo": n_pairs / (len(train_dl) * cfg.photos_per_batch),
               "val_srcc": summary["srcc"], "val_top1_quality": summary["top1_quality"],
               "minutes": (time.time() - t0) / 60}
        history.append(row)
        log(f"epoch {epoch} ({row['stage']}): train loss {row['train_loss']:.4f}  val SRCC {row['val_srcc']:.4f}  "
            f"top-1 {row['val_top1_quality']:.4f}  ({row['minutes']:.1f} min)")
        if summary["srcc"] > best:
            best = summary["srcc"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "epoch": epoch,
                        "val_srcc": best, "model_kwargs": {}}, out_path)
            log(f"  saved best so far to {out_path.name}")
    return pd.DataFrame(history)
