import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MANIFEST_CSV = "tiles_manifest.csv"
OUTPUT_DIR = Path("checkpoints/segformer_b2_greenscape")

MODEL_NAME = "nvidia/segformer-b2-finetuned-ade-512-512"
NUM_CLASSES = 3
IGNORE_INDEX = 255  # Use 255 in masks for unlabeled/nodata borders

CLASS_NAMES = {
    0: "background",
    1: "grassland",
    2: "tall_vegetation",
}

# Tune class weights from training pixel frequencies if tall_vegetation is rare
CLASS_WEIGHTS = [0.7, 1.1, 1.6]
DICE_WEIGHT = 0.5          # Total loss = (1 - DICE_WEIGHT) * CE + DICE_WEIGHT * SoftDice

IMAGE_SIZE = 512
BATCH_SIZE = 8
EPOCHS = 30
LR = 6e-5
WEIGHT_DECAY = 1e-2
VAL_REGION_FRACTION = 0.2
SEED = 42
NUM_WORKERS = 4
USE_AMP = True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class GeoSegmentationDataset(Dataset):
    """Loads RGB + mask tiles with spatial-safe geometric & radiometric augmentations."""

    def __init__(self, df: pd.DataFrame, image_size: int = 512, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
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
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=IGNORE_INDEX)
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
                constant_values=IGNORE_INDEX,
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


@torch.inference_mode()
def evaluate(model, loader, device, num_classes: int, ignore_index: int):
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
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1e-8), np.nan)
    miou = float(np.nanmean(iou))
    per_class = {CLASS_NAMES.get(i, str(i)): (None if np.isnan(iou[i]) else round(float(iou[i]), 4)) for i in range(num_classes)}
    return miou, per_class


def main():
    seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(MANIFEST_CSV)
    train_df, val_df = split_by_region(df, VAL_REGION_FRACTION, SEED)
    print(f"Train tiles: {len(train_df)} | Val tiles: {len(val_df)} | Val regions: {sorted(val_df['region'].unique())}")

    train_ds = GeoSegmentationDataset(train_df, image_size=IMAGE_SIZE, is_train=True)
    val_ds = GeoSegmentationDataset(val_df, image_size=IMAGE_SIZE, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = SegformerForSemanticSegmentation.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_CLASSES,
        id2label=CLASS_NAMES,
        label2id={v: k for k, v in CLASS_NAMES.items()},
        ignore_mismatched_sizes=True,
    ).to(device)

    criterion = CombinedSegLoss(NUM_CLASSES, CLASS_WEIGHTS, DICE_WEIGHT, IGNORE_INDEX).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    total_steps = max(1, EPOCHS * len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: max(0.05, 0.5 * (1.0 + math.cos(math.pi * step / total_steps)))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type == "cuda"))

    best_miou = -1.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for pixel_values, labels in train_loader:
            pixel_values = pixel_values.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(USE_AMP and device.type == "cuda")):
                outputs = model(pixel_values=pixel_values)
                logits = F.interpolate(outputs.logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(train_loader))
        val_miou, per_class_iou = evaluate(model, val_loader, device, NUM_CLASSES, IGNORE_INDEX)

        record = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_miou": round(val_miou, 4),
            "per_class_iou": per_class_iou,
        }
        history.append(record)
        print(f"Epoch {epoch:02d}/{EPOCHS} | loss={avg_loss:.4f} | val_mIoU={val_miou:.4f} | IoU={per_class_iou}")

        if val_miou > best_miou:
            best_miou = val_miou
            model.save_pretrained(OUTPUT_DIR)
            processor.save_pretrained(OUTPUT_DIR)

    with open(OUTPUT_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Done. Best val mIoU: {best_miou:.4f} | Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()