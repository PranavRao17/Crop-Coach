"""Fine-tune the two-stream ResNet ranker on GAICD train, choosing the epoch on GAICD val.

Usage:
    python scripts/train_resnet.py                    # full run, saves models/resnet_ranker.pt
    python scripts/train_resnet.py --smoke            # a few photos, to check that everything runs
    python scripts/train_resnet.py --lr-backbone 3e-5 --name resnet_lr3e-5

Writes results/val_<name>_history.csv (one row per epoch).
"""

import argparse
import sys

from cropcoach.data import PROJECT_ROOT, load_split
from cropcoach.models.resnet_train import TrainConfig, train


def main():
    d = TrainConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="resnet_ranker")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 24 train and 8 val photos, 1+1 epochs")
    for field in ["head_epochs", "epochs", "crops_per_photo", "photos_per_batch", "workers", "seed"]:
        ap.add_argument("--" + field.replace("_", "-"), type=int, default=getattr(d, field))
    for field in ["lr_head", "lr_backbone", "weight_decay", "jitter"]:
        ap.add_argument("--" + field.replace("_", "-"), type=float, default=getattr(d, field))
    args = ap.parse_args()

    cfg = TrainConfig(**{k: getattr(args, k) for k in TrainConfig.__dataclass_fields__ if hasattr(args, k)})
    train_photos, val_photos = load_split("train"), load_split("val")
    name = args.name
    if args.smoke:
        train_photos, val_photos = train_photos[:24], val_photos[:8]
        cfg.head_epochs, cfg.epochs, name = 1, 1, name + "_smoke"
    print(f"{name}: {len(train_photos)} train photos, {len(val_photos)} val photos, {cfg}", flush=True)

    history = train(train_photos, val_photos, cfg, PROJECT_ROOT / "models" / f"{name}.pt",
                    log=lambda m: print(m, flush=True))
    out = PROJECT_ROOT / "results" / f"val_{name}_history.csv"
    history.to_csv(out, index=False)
    print(f"\n{history.round(4).to_string(index=False)}\nSaved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
