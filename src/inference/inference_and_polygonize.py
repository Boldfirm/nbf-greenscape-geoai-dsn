import time
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from rasterio.features import shapes
from rasterio.windows import Window
from shapely.geometry import shape, mapping
from shapely.validation import make_valid
import geopandas as gpd
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "nvidia/segformer-b2-finetuned-ade-512-512"  # Replace with your fine-tuned checkpoint
INPUT_TIF = "sample_drone_tile.tif"
OUTPUT_GEOJSON = "predicted_vegetation.geojson"

TILE_SIZE = 512
STRIDE = 384            # 25% overlap for seam-free blending
BATCH_SIZE = 4
USE_FP16 = True         # Recommended on Tesla EC2 GPUs (T4 / L4 / A10G)

# Map your model's output class IDs to names
CLASS_NAMES = {
    0: "background",
    1: "grassland",
    2: "tall_vegetation",
}

# Post-processing parameters tuned for fAIr polygon metrics (units: pixels/map CRS)
MIN_AREA_MAP_UNITS = 1.5       # Drop tiny noise polygons (adjust to match CRS units, e.g., m^2)
SIMPLIFY_TOLERANCE = 0.25      # Douglas-Peucker tolerance; tune on validation for fAIr F1 vs vertices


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
):
    """Reads a GeoTIFF, runs batched FP16 SegFormer inference, and blends overlaps."""
    t_read_start = time.perf_counter()
    with rasterio.open(src_path) as src:
        profile = src.profile.copy()
        crs = src.crs
        transform = src.transform
        # Read first 3 bands (RGB) -> H x W x C
        rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
    t_read = time.perf_counter() - t_read_start

    h, w, _ = rgb.shape
    coords = generate_tile_coords(h, w, TILE_SIZE, STRIDE)
    blend_window = make_hann_window_2d(TILE_SIZE)

    prob_accum = np.zeros((num_classes, h, w), dtype=np.float32)
    weight_accum = np.zeros((h, w), dtype=np.float32)

    t_gpu_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize()

    for i in range(0, len(coords), BATCH_SIZE):
        batch_coords = coords[i : i + BATCH_SIZE]
        tiles = []
        for y, x in batch_coords:
            patch = rgb[y : y + TILE_SIZE, x : x + TILE_SIZE]
            # Pad if input raster is smaller than TILE_SIZE
            if patch.shape[0] < TILE_SIZE or patch.shape[1] < TILE_SIZE:
                pad_h = TILE_SIZE - patch.shape[0]
                pad_w = TILE_SIZE - patch.shape[1]
                patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            tiles.append(patch)

        inputs = processor(images=tiles, return_tensors="pt", do_resize=False)
        pixel_values = inputs["pixel_values"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(USE_FP16 and device.type == "cuda")):
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits  # (B, C, H/4, W/4)
            probs = F.interpolate(
                logits, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False
            )
            probs = F.softmax(probs, dim=1)

        probs_np = probs.float().cpu().numpy()

        for (y, x), p in zip(batch_coords, probs_np):
            ph = min(TILE_SIZE, h - y)
            pw = min(TILE_SIZE, w - x)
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
) -> gpd.GeoDataFrame:
    """Converts a class mask into topology-valid, vertex-simplified polygons."""
    records = []
    vertex_counts = []

    for class_id, class_name in class_names.items():
        if class_id == 0:
            continue  # Skip background

        binary_mask = (mask == class_id).astype(np.uint8)
        if binary_mask.sum() == 0:
            continue

        for geom_dict, val in shapes(binary_mask, mask=(binary_mask == 1), transform=transform):
            geom = shape(geom_dict)
            if not geom.is_valid:
                geom = make_valid(geom)

            if geom.area < min_area:
                continue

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

    gdf = gpd.GeoDataFrame(records, crs=crs) if records else gpd.GeoDataFrame(
        columns=["class_id", "class_name", "area", "vertex_count", "geometry"], crs=crs
    )
    return gdf, vertex_counts


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | FP16: {USE_FP16 and device.type == 'cuda'}")

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = SegformerForSemanticSegmentation.from_pretrained(
        MODEL_NAME,
        num_labels=len(CLASS_NAMES),
        id2label=CLASS_NAMES,
        label2id={v: k for k, v in CLASS_NAMES.items()},
        ignore_mismatched_sizes=True,  # Safe when swapping heads on pretrained backbone
    ).to(device)
    model.eval()

    # Warm-up pass (prevents CUDA init overhead from skewing latency logs)
    if device.type == "cuda":
        dummy = torch.zeros((1, 3, TILE_SIZE, TILE_SIZE), device=device)
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_FP16):
            _ = model(pixel_values=dummy)
        torch.cuda.synchronize()

    # 1. Inference
    pred_mask, crs, transform, _, t_read, t_gpu, num_tiles = run_tiled_inference(
        INPUT_TIF, model, processor, device, num_classes=len(CLASS_NAMES)
    )

    # 2. Polygonization & Simplification
    t_poly_start = time.perf_counter()
    gdf, vertex_counts = polygonize_and_simplify(
        pred_mask, transform, crs, CLASS_NAMES, MIN_AREA_MAP_UNITS, SIMPLIFY_TOLERANCE
    )
    t_poly = time.perf_counter() - t_poly_start

    # 3. Export
    Path(OUTPUT_GEOJSON).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(OUTPUT_GEOJSON, driver="GeoJSON")

    # 4. Latency & fAIr-proxy Summary
    total_time = t_read + t_gpu + t_poly
    avg_verts = float(np.mean(vertex_counts)) if vertex_counts else 0.0
    report = {
        "input_tif": INPUT_TIF,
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


if __name__ == "__main__":
    main()