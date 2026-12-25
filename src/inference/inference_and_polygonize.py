import argparse
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.validation import make_valid
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config


def make_hann_window_2d(size: int) -> np.ndarray:
    """2D Hann window to smoothly blend overlapping tile predictions."""
    w = np.hanning(size).astype(np.float32)
    w2d = np.outer(w, w)
    # Prevent exact zeros on borders so edge pixels still receive valid weights
    return np.clip(w2d, 1e-3, 1.0)


def generate_tile_coords(height: int, width: int, tile_size: int, stride: int):
    """Generate (row, col) top-left coordinates covering the full raster."""
    ys = list(range(0, max(1, height - tile_size + 1), stride))
    xs = list(range(0, max(1, width - tile_size + 1), stride))
    if ys[-1] + tile_size < height:
        ys.append(max(0, height - tile_size))
    if xs[-1] + tile_size < width:
        xs.append(max(0, width - tile_size))
    return [(y, x) for y in ys for x in xs]


@torch.inference_mode()
def run_tiled_inference(
    src_path: str,
    model: SegformerForSemanticSegmentation,
    processor: AutoImageProcessor,
    device: torch.device,
    num_classes: int,
    tile_size: int,
    stride: int,
    batch_size: int,
    use_fp16: bool,
):
    """Reads a GeoTIFF, runs batched FP16 SegFormer inference, and blends overlaps."""
    t_read_start = time.perf_counter()
    with rasterio.open(src_path) as src:
        profile = src.profile.copy()
        crs = src.crs
        transform = src.transform
        # Read first 3 bands (RGB) -> H x W x C
        bands = [1, 2, 3] if src.count >= 3 else [1] * 3
        rgb = np.moveaxis(src.read(bands), 0, -1)
    t_read = time.perf_counter() - t_read_start

    h, w, _ = rgb.shape
    coords = generate_tile_coords(h, w, tile_size, stride)
    blend_window = make_hann_window_2d(tile_size)

    prob_accum = np.zeros((num_classes, h, w), dtype=np.float32)
    weight_accum = np.zeros((h, w), dtype=np.float32)

    t_gpu_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize()

    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i : i + batch_size]
        tiles = []
        for y, x in batch_coords:
            patch = rgb[y : y + tile_size, x : x + tile_size]
            # Pad if input raster is smaller than tile_size
            if patch.shape[0] < tile_size or patch.shape[1] < tile_size:
                pad_h = tile_size - patch.shape[0]
                pad_w = tile_size - patch.shape[1]
                patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            tiles.append(patch)

        inputs = processor(images=tiles, return_tensors="pt", do_resize=False)
        pixel_values = inputs["pixel_values"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=torch.float16, enabled=(use_fp16 and device.type == "cuda")
        ):
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits  # (B, C, H/4, W/4)
            probs = F.interpolate(
                logits, size=(tile_size, tile_size), mode="bilinear", align_corners=False
            )
            probs = F.softmax(probs, dim=1)

        probs_np = probs.float().cpu().numpy()

        for (y, x), p in zip(batch_coords, probs_np):
            ph = min(tile_size, h - y)
            pw = min(tile_size, w - x)
            w_patch = blend_window[:ph, :pw]
            prob_accum[:, y : y + ph, x : x + pw] += p[:, :ph, :pw] * w_patch
            weight_accum[y : y + ph, x : x + pw] += w_patch

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_gpu = time.perf_counter() - t_gpu_start

    # Normalize blended probabilities and pick class mask
    prob_accum /= np.maximum(weight_accum[None, :, :], 1e-6)
    pred_mask = np.argmax(prob_accum, axis=0).astype(np.uint8)

    return pred_mask, crs, transform, profile, t_read, t_gpu, len(coords)


def polygonize_and_simplify(
    mask: np.ndarray,
    transform,
    crs,
    class_names: dict,
    min_area: float,
    simplify_tol: float,
):
    """Converts a class mask into topology-valid, vertex-simplified polygons."""
    records = []
    vertex_counts = []

    for class_id, class_name in class_names.items():
        if class_id == 0:
            continue  # Skip background

        binary_mask = (mask == class_id).astype(np.uint8)
        if binary_mask.sum() == 0:
            continue

        for geom_dict, _ in shapes(binary_mask, mask=(binary_mask == 1), transform=transform):
            geom = shape(geom_dict)
            if not geom.is_valid:
                geom = make_valid(geom)

            if geom.area < min_area:
                continue

            if simplify_tol > 0:
                geom = geom.simplify(simplify_tol, preserve_topology=True)
            if geom.is_empty or geom.area < min_area:
                continue

            # Count vertices for fAIr monitoring
            if geom.geom_type == "Polygon":
                n_verts = len(geom.exterior.coords) + sum(len(r.coords) for r in geom.interiors)
            elif geom.geom_type == "MultiPolygon":
                n_verts = sum(
                    len(p.exterior.coords) + sum(len(r.coords) for r in p.interiors)
                    for p in geom.geoms
                )
            else:
                continue

            vertex_counts.append(n_verts)
            records.append(
                {
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "area": float(geom.area),
                    "vertex_count": int(n_verts),
                    "geometry": geom,
                }
            )

    if records:
        gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    else:
        gdf = gpd.GeoDataFrame(
            {"class_id": [], "class_name": [], "area": [], "vertex_count": [], "geometry": []},
            geometry="geometry",
            crs=crs,
        )
    return gdf, vertex_counts


def infer_vector_driver(output_path: Path) -> str:
    suffix = output_path.suffix.lower()
    if suffix == ".gpkg":
        return "GPKG"
    if suffix in {".geojson", ".json"}:
        return "GeoJSON"
    raise ValueError(f"Unsupported vector output extension '{suffix}'. Use .geojson or .gpkg.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiled SegFormer inference and polygonize vegetation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--model", type=str, default=None, help="Override model path or Hugging Face ID.")
    parser.add_argument("--input", type=str, default=None, help="Override input GeoTIFF path.")
    parser.add_argument("--output", type=str, default=None, help="Override output GeoJSON/GeoPackage path.")
    parser.add_argument("--tile-size", type=int, default=None, help="Override inference tile size.")
    parser.add_argument("--stride", type=int, default=None, help="Override sliding-window stride.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override inference batch size.")
    parser.add_argument("--min-area", type=float, default=None, help="Override minimum polygon area.")
    parser.add_argument("--simplify-tolerance", type=float, default=None, help="Override Douglas-Peucker tolerance.")
    parser.add_argument("--no-fp16", action="store_true", help="Disable FP16 autocast.")
    parser.add_argument("--report-json", type=str, default=None, help="Override JSON report output path.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    classes_cfg = cfg["classes"]
    class_names = {int(k): str(v) for k, v in classes_cfg["id2label"].items()}

    inf_cfg = cfg["inference"]
    model_name = args.model or inf_cfg["model_path"]
    input_tif = args.input or inf_cfg["input_tif"]
    output_vector = Path(args.output or inf_cfg["output_vector"])
    tile_size = args.tile_size if args.tile_size is not None else int(inf_cfg["tile_size"])
    stride = args.stride if args.stride is not None else int(inf_cfg["stride"])
    batch_size = args.batch_size if args.batch_size is not None else int(inf_cfg["batch_size"])
    use_fp16 = False if args.no_fp16 else bool(inf_cfg["use_fp16"])
    min_area = args.min_area if args.min_area is not None else float(inf_cfg["min_area_map_units"])
    simplify_tol = (
        args.simplify_tolerance if args.simplify_tolerance is not None else float(inf_cfg["simplify_tolerance"])
    )
    report_json = args.report_json or inf_cfg.get("report_json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | FP16: {use_fp16 and device.type == 'cuda'}")

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=len(class_names),
        id2label=class_names,
        label2id={v: k for k, v in class_names.items()},
        ignore_mismatched_sizes=True,  # Safe when swapping heads on pretrained backbone
    ).to(device)
    model.eval()

    # Warm-up pass (prevents CUDA init overhead from skewing latency logs)
    if device.type == "cuda":
        dummy = torch.zeros((1, 3, tile_size, tile_size), device=device)
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            _ = model(pixel_values=dummy)
        torch.cuda.synchronize()

    # 1. Inference
    pred_mask, crs, transform, _, t_read, t_gpu, num_tiles = run_tiled_inference(
        input_tif,
        model,
        processor,
        device,
        num_classes=len(class_names),
        tile_size=tile_size,
        stride=stride,
        batch_size=batch_size,
        use_fp16=use_fp16,
    )

    # 2. Polygonization & Simplification
    t_poly_start = time.perf_counter()
    gdf, vertex_counts = polygonize_and_simplify(
        pred_mask, transform, crs, class_names, min_area, simplify_tol
    )
    t_poly = time.perf_counter() - t_poly_start

    # 3. Export
    output_vector.parent.mkdir(parents=True, exist_ok=True)
    driver = infer_vector_driver(output_vector)
    gdf.to_file(output_vector, driver=driver)

    # 4. Latency & fAIr-proxy Summary
    total_time = t_read + t_gpu + t_poly
    avg_verts = float(np.mean(vertex_counts)) if vertex_counts else 0.0
    report = {
        "input_tif": input_tif,
        "output_vector": str(output_vector),
        "driver": driver,
        "num_tiles": num_tiles,
        "latency_sec": {
            "io_read": round(t_read, 4),
            "gpu_forward_and_blend": round(t_gpu, 4),
            "polygonize_and_simplify": round(t_poly, 4),
            "total_end_to_end": round(total_time, 4),
            "ms_per_tile_gpu": round((t_gpu / max(1, num_tiles)) * 1000, 2),
        },
        "polygons": {
            "count": int(len(gdf)),
            "mean_vertex_count": round(avg_verts, 2),
            "total_vertices": int(sum(vertex_counts)),
        },
    }
    print(json.dumps(report, indent=2))
    if report_json:
        report_path = Path(report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
