"""Build a region-grouped tile manifest CSV for leakage-free spatial cross-validation."""

import argparse
import math
import random
import sys
from pathlib import Path

import pandas as pd
import rasterio

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config

RASTER_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def index_rasters(root: Path) -> dict[Path, Path]:
    """Map relative path without suffix -> full file path."""
    mapping: dict[Path, Path] = {}
    if not root.exists():
        return mapping
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in RASTER_EXTS:
            rel_stem = p.relative_to(root).with_suffix("")
            mapping[rel_stem] = p
    return mapping


def find_mask_path(rel_stem: Path, masks_map: dict[Path, Path], mask_suffix: str) -> Path | None:
    if rel_stem in masks_map:
        return masks_map[rel_stem]
    if mask_suffix:
        alt_stem = rel_stem.with_name(f"{rel_stem.name}{mask_suffix}")
        if alt_stem in masks_map:
            return masks_map[alt_stem]
    return None


def read_raster_meta(path: Path) -> tuple[int, int, str, tuple[float, float] | None]:
    with rasterio.open(path) as src:
        crs_str = str(src.crs) if src.crs else ""
        centroid = None
        if src.crs is not None:
            b = src.bounds
            centroid = (0.5 * (b.left + b.right), 0.5 * (b.bottom + b.top))
        return int(src.width), int(src.height), crs_str, centroid


def infer_region(
    rel_stem: Path,
    strategy: str,
    centroid: tuple[float, float] | None,
    prefix_delimiter: str,
    prefix_tokens: int,
    grid_size: float,
) -> str:
    if strategy == "auto":
        if len(rel_stem.parts) > 1:
            strategy = "parent_dir"
        elif centroid is not None:
            strategy = "spatial_grid"
        else:
            strategy = "prefix"

    if strategy == "parent_dir":
        return rel_stem.parts[0] if len(rel_stem.parts) > 1 else "root"

    if strategy == "spatial_grid":
        if centroid is None:
            return "ungrouped"
        gx = math.floor(centroid[0] / grid_size)
        gy = math.floor(centroid[1] / grid_size)
        return f"grid_{gx}_{gy}"

    if strategy == "prefix":
        tokens = rel_stem.name.split(prefix_delimiter)
        return prefix_delimiter.join(tokens[: max(1, prefix_tokens)])

    raise ValueError(f"Unknown region strategy: {strategy}")


def assign_region_folds(regions: list[str], n_folds: int, seed: int) -> dict[str, int]:
    """Greedy largest-region-first bin packing into n_folds for balanced spatial CV."""
    counts: dict[str, int] = {}
    for r in regions:
        counts[r] = counts.get(r, 0) + 1

    unique_regions = list(counts.keys())
    rng = random.Random(seed)
    rng.shuffle(unique_regions)
    unique_regions.sort(key=lambda r: counts[r], reverse=True)

    k = max(1, min(n_folds, len(unique_regions)))
    fold_sizes = [0] * k
    region_to_fold: dict[str, int] = {}

    for reg in unique_regions:
        target_fold = min(range(k), key=lambda f: fold_sizes[f])
        region_to_fold[reg] = target_fold
        fold_sizes[target_fold] += counts[reg]

    return region_to_fold


def assign_fraction_splits(regions: list[str], val_fraction: float, seed: int) -> dict[str, str]:
    counts: dict[str, int] = {}
    for r in regions:
        counts[r] = counts.get(r, 0) + 1

    unique_regions = sorted(counts.keys())
    rng = random.Random(seed)
    rng.shuffle(unique_regions)

    target_val = max(1, int(len(regions) * val_fraction))
    val_regions: set[str] = set()
    val_count = 0
    for reg in unique_regions:
        if val_count < target_val and len(val_regions) < max(1, len(unique_regions) - 1):
            val_regions.add(reg)
            val_count += counts[reg]

    return {reg: ("val" if reg in val_regions else "train") for reg in unique_regions}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build region-grouped tile manifest CSV.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--images-dir", type=str, default=None, help="Override images directory.")
    parser.add_argument("--masks-dir", type=str, default=None, help="Override masks directory.")
    parser.add_argument("--output", type=str, default=None, help="Override output manifest CSV path.")
    parser.add_argument(
        "--region-strategy",
        type=str,
        choices=["auto", "parent_dir", "prefix", "spatial_grid"],
        default=None,
        help="How to group tiles into geographic regions.",
    )
    parser.add_argument("--mask-suffix", type=str, default="_mask", help="Optional mask filename suffix.")
    parser.add_argument("--prefix-delimiter", type=str, default="_", help="Delimiter for prefix region strategy.")
    parser.add_argument("--prefix-tokens", type=int, default=2, help="Number of prefix tokens for region ID.")
    parser.add_argument("--grid-size", type=float, default=500.0, help="Spatial grid cell size in CRS units.")
    parser.add_argument("--val-fraction", type=float, default=None, help="Validation fraction when n_folds <= 1.")
    parser.add_argument("--n-folds", type=int, default=None, help="Number of region-grouped CV folds.")
    parser.add_argument("--val-fold", type=int, default=None, help="Fold index marked as val.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg["data"]

    images_dir = Path(args.images_dir or data_cfg["images_dir"])
    masks_dir = Path(args.masks_dir or data_cfg["masks_dir"])
    output_csv = Path(args.output or data_cfg["manifest_csv"])
    strategy = args.region_strategy or data_cfg.get("region_strategy", "auto")
    val_fraction = args.val_fraction if args.val_fraction is not None else float(data_cfg["val_region_fraction"])
    n_folds = args.n_folds if args.n_folds is not None else int(data_cfg.get("n_folds", 5))
    val_fold = args.val_fold if args.val_fold is not None else int(data_cfg.get("val_fold", 0))
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])

    images_map = index_rasters(images_dir)
    masks_map = index_rasters(masks_dir)

    if not images_map:
        raise FileNotFoundError(f"No raster images found under {images_dir}")

    rows = []
    skipped_missing_mask = 0
    skipped_dim_mismatch = 0

    for rel_stem, img_path in images_map.items():
        mask_path = find_mask_path(rel_stem, masks_map, args.mask_suffix)
        if mask_path is None:
            skipped_missing_mask += 1
            continue

        img_w, img_h, crs_str, centroid = read_raster_meta(img_path)
        mask_w, mask_h, _, _ = read_raster_meta(mask_path)
        if (img_w, img_h) != (mask_w, mask_h):
            skipped_dim_mismatch += 1
            print(f"[WARN] Dimension mismatch for {img_path} ({img_w}x{img_h}) vs {mask_path} ({mask_w}x{mask_h}); skipping.")
            continue

        region = infer_region(
            rel_stem=rel_stem,
            strategy=strategy,
            centroid=centroid,
            prefix_delimiter=args.prefix_delimiter,
            prefix_tokens=args.prefix_tokens,
            grid_size=args.grid_size,
        )
        rows.append(
            {
                "image_path": str(img_path),
                "mask_path": str(mask_path),
                "region": region,
                "width": img_w,
                "height": img_h,
                "crs": crs_str,
            }
        )

    if not rows:
        raise RuntimeError("No valid image-mask pairs were found.")

    df = pd.DataFrame(rows)
    regions = df["region"].astype(str).tolist()

    if n_folds > 1:
        region_to_fold = assign_region_folds(regions, n_folds=n_folds, seed=seed)
        df["fold"] = df["region"].map(region_to_fold).astype(int)
        df["split"] = df["fold"].apply(lambda f: "val" if f == val_fold else "train")
    else:
        region_to_split = assign_fraction_splits(regions, val_fraction=val_fraction, seed=seed)
        df["fold"] = df["region"].map(lambda r: 0 if region_to_split[r] == "val" else 1)
        df["split"] = df["region"].map(region_to_split)

    df = df[["image_path", "mask_path", "region", "fold", "split", "width", "height", "crs"]]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"Manifest written: {output_csv} ({len(df)} pairs)")
    print(f"Regions: {df['region'].nunique()} | Train: {(df['split'] == 'train').sum()} | Val: {(df['split'] == 'val').sum()}")
    if skipped_missing_mask or skipped_dim_mismatch:
        print(f"Skipped: missing_mask={skipped_missing_mask}, dim_mismatch={skipped_dim_mismatch}")


if __name__ == "__main__":
    main()
