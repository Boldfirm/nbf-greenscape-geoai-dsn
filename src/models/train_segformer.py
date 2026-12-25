import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class GeoSegmentationDataset(Dataset):
    """Loads RGB + mask tiles with spatial-safe geometric & radiometric augmentations."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: int = 512,
        ignore_index: int = 255,
        is_train: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.ignore_index = ignore_index
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _read_rgb(path: str) -> np.ndarray:
        with rasterio.open(path) as src:
            bands = [1, 2, 3] if src.count >= 3 else [1] * 3
            arr = src.read(bands)  # (C, H, W)
        return np.moveaxis(arr, 0, -1)  # (H, W, C)

    @staticmethod
    def _read_mask(path: str) -> np.ndarray:
        with rasterio.open(path) as src:
            mask = src.read(1)
        return mask.astype(np.int64)

    def _random_crop_pair(self, img: np.ndarray, mask: np.ndarray):
        h, w, _ = img.shape
        th, tw = self.image_size, self.image_size

        if h < th or w < tw:
            pad_h = max(0, th - h)
            pad_w = max(0, tw - w)
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            mask = np.pad(
                mask,
                ((0, pad_h), (0, pad_w)),
                mode="constant",
                constant_values=self.ignore_index,
            )
            h, w, _ = img.shape

        top = random.randint(0, h - th)
        left = random.randint(0, w - tw)
        return img[top : top + th, left : left + tw], mask[top : top + th, left : left + tw]

    def _center_crop_pair(self, img: np.ndarray, mask: np.ndarray):
        h, w, _ = img.shape
        th, tw = self.image_size, self.image_size
        if h != th or w != tw:
            img = np.pad(img, ((0, max(0, th - h)), (0, max(0, tw - w)), (0, 0)), mode="reflect")[:th, :tw]
            mask = np.pad(
                mask,
                ((0, max(0, th - h)), (0, max(0, tw - w))),
                mode="constant",
                constant_values=self.ignore_index,
            )[:th, :tw]
        return img, mask

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = self._read_rgb(row["image_path"])
        mask = self._read_mask(row["mask_path"])

        if self.is_train:
            img, mask = self._random_crop_pair(img, mask)

            # D4 dihedral symmetry (flips + 90-deg rotations) fits overhead drone imagery
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k).copy()
                mask = np.rot90(mask, k).copy()
            if random.random() < 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
            if random.random() < 0.5:
                img = np.flipud(img).copy()
                mask = np.flipud(mask).copy()

            # Mild brightness/contrast jitter (keep subtle to preserve vegetation spectral cues)
            if random.random() < 0.5:
                gain = random.uniform(0.88, 1.12)
                bias = random.uniform(-8.0, 8.0)
                img = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        else:
            img, mask = self._center_crop_pair(img, mask)

        # Normalize to ImageNet stats expected by SegFormer
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img.astype(np.float32) / 255.0 - mean) / std
        pixel_values = torch.from_numpy(np.moveaxis(img_norm, -1, 0)).float()
        labels = torch.from_numpy(mask).long()
        return pixel_values, labels


class CombinedSegLoss(nn.Module):
    """Weighted Cross-Entropy + Soft Dice loss (ignoring IGNORE_INDEX pixels)."""

    def __init__(self, num_classes: int, class_weights: list[float], dice_weight: float, ignore_index: int):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("ce_weights", weight_tensor)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W), targets: (B, H, W)
        ce = F.cross_entropy(logits, targets, weight=self.ce_weights, ignore_index=self.ignore_index)

        valid_mask = (targets != self.ignore_index).float()
        safe_targets = torch.where(targets == self.ignore_index, torch.zeros_like(targets), targets)
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        one_hot = one_hot * valid_mask.unsqueeze(1)

        probs = F.softmax(logits, dim=1) * valid_mask.unsqueeze(1)
        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dim=dims)
        cardinality = (probs + one_hot).sum(dim=dims)
        dice_per_class = (2.0 * intersection + 1e-5) / (cardinality + 1e-5)
        dice_loss = 1.0 - dice_per_class.mean()

        return (1.0 - self.dice_weight) * ce + self.dice_weight * dice_loss


def split_by_region(df: pd.DataFrame, val_fraction: float, seed: int):
    """Groups tiles by geographic region/site to prevent spatial leakage."""
    regions = sorted(df["region"].astype(str).unique())
    rng = random.Random(seed)
    rng.shuffle(regions)

    target_val_rows = max(1, int(len(df) * val_fraction))
    val_regions = set()
    val_rows = 0

    for reg in regions:
        count = int((df["region"].astype(str) == reg).sum())
        if val_rows < target_val_rows and len(val_regions) < len(regions) - 1:
            val_regions.add(reg)
            val_rows += count

    val_df = df[df["region"].astype(str).isin(val_regions)]
    train_df = df[~df["region"].astype(str).isin(val_regions)]
    return train_df, val_df


def resolve_train_val_split(
    df: pd.DataFrame,
    val_fraction: float,
    seed: int,
    val_fold: int | None = None,
):
    """Use precomputed fold/split columns if present, else group by region."""
    if val_fold is not None and "fold" in df.columns:
        val_df = df[df["fold"].astype(int) == int(val_fold)]
        train_df = df[df["fold"].astype(int) != int(val_fold)]
        if len(train_df) > 0 and len(val_df) > 0:
            return train_df, val_df

    if "split" in df.columns:
        splits = df["split"].astype(str).str.lower()
        val_df = df[splits == "val"]
        train_df = df[splits == "train"]
        if len(train_df) > 0 and len(val_df) > 0:
            return train_df, val_df

    return split_by_region(df, val_fraction, seed)


@torch.inference_mode()
def evaluate(model, loader, device, num_classes: int, ignore_index: int, class_names: dict[int, str]):
    model.eval()
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    for pixel_values, labels in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(pixel_values=pixel_values)
        logits = F.interpolate(outputs.logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
        preds = logits.argmax(dim=1)

        valid = labels != ignore_index
        p = preds[valid]
        t = labels[valid]
        idx = t * num_classes + p
        conf_mat += torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

    cm = conf_mat.cpu().numpy()
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    iou_denom = tp + fp + fn
    iou = np.where(iou_denom > 0, tp / np.maximum(iou_denom, 1e-8), np.nan)
    miou = float(np.nanmean(iou))

    f1_denom = 2.0 * tp + fp + fn
    f1 = np.where(f1_denom > 0, (2.0 * tp) / np.maximum(f1_denom, 1e-8), np.nan)
    macro_f1 = float(np.nanmean(f1))

    per_class_iou = {
        class_names.get(i, str(i)): (None if np.isnan(iou[i]) else round(float(iou[i]), 4))
        for i in range(num_classes)
    }
    per_class_f1 = {
        class_names.get(i, str(i)): (None if np.isnan(f1[i]) else round(float(f1[i]), 4))
        for i in range(num_classes)
    }
    return miou, per_class_iou, macro_f1, per_class_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SegFormer for GreenScape vegetation segmentation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--manifest", type=str, default=None, help="Override manifest CSV path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override checkpoint output directory.")
    parser.add_argument("--backbone", type=str, default=None, help="Override pretrained SegFormer backbone.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--val-fold", type=int, default=None, help="Override validation fold index.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    seed_everything(seed)

    classes_cfg = cfg["classes"]
    num_classes = int(classes_cfg["num_classes"])
    ignore_index = int(classes_cfg["ignore_index"])
    class_names = {int(k): str(v) for k, v in classes_cfg["id2label"].items()}

    data_cfg = cfg["data"]
    manifest_csv = args.manifest or data_cfg["manifest_csv"]
    val_region_fraction = float(data_cfg["val_region_fraction"])
    val_fold = args.val_fold if args.val_fold is not None else data_cfg.get("val_fold")
    image_size = int(data_cfg["image_size"])
    num_workers = int(data_cfg["num_workers"])

    model_cfg = cfg["model"]
    model_name = args.backbone or model_cfg["backbone"]
    output_dir = Path(args.output_dir or model_cfg["checkpoint_dir"])

    train_cfg = cfg["train"]
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg["batch_size"])
    epochs = args.epochs if args.epochs is not None else int(train_cfg["epochs"])
    lr = args.lr if args.lr is not None else float(train_cfg["lr"])
    weight_decay = float(train_cfg["weight_decay"])
    class_weights = [float(w) for w in train_cfg["class_weights"]]
    dice_weight = float(train_cfg["dice_weight"])
    use_amp = bool(train_cfg["use_amp"])
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.05))

    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(manifest_csv)
    train_df, val_df = resolve_train_val_split(df, val_region_fraction, seed, val_fold=val_fold)
    val_regions = sorted(val_df["region"].astype(str).unique()) if "region" in val_df.columns else []
    print(f"Train tiles: {len(train_df)} | Val tiles: {len(val_df)} | Val regions: {val_regions}")

    train_ds = GeoSegmentationDataset(train_df, image_size=image_size, ignore_index=ignore_index, is_train=True)
    val_ds = GeoSegmentationDataset(val_df, image_size=image_size, ignore_index=ignore_index, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=num_classes,
        id2label=class_names,
        label2id={v: k for k, v in class_names.items()},
        ignore_mismatched_sizes=True,
    ).to(device)

    criterion = CombinedSegLoss(num_classes, class_weights, dice_weight, ignore_index).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    best_miou = -1.0
    best_record = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for pixel_values, labels in train_loader:
            pixel_values = pixel_values.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.float16, enabled=(use_amp and device.type == "cuda")
            ):
                outputs = model(pixel_values=pixel_values)
                logits = F.interpolate(outputs.logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(train_loader))
        val_miou, per_class_iou, val_f1, per_class_f1 = evaluate(
            model, val_loader, device, num_classes, ignore_index, class_names
        )

        record = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_miou": round(val_miou, 4),
            "val_macro_f1": round(val_f1, 4),
            "per_class_iou": per_class_iou,
            "per_class_f1": per_class_f1,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_mIoU={val_miou:.4f} | val_F1={val_f1:.4f} | IoU={per_class_iou}"
        )

        if val_miou > best_miou:
            best_miou = val_miou
            best_record = record
            model.save_pretrained(output_dir)
            processor.save_pretrained(output_dir)

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    if best_record is not None:
        with open(output_dir / "best_metrics.json", "w", encoding="utf-8") as f:
            json.dump(best_record, f, indent=2)
    print(f"Done. Best val mIoU: {best_miou:.4f} | Saved to {output_dir}")


if __name__ == "__main__":
    main()
