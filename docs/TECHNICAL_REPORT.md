# GreenScape GeoAI Vegetation Segmentation — Technical Report

**Challenge:** GreenScape: The GeoAI Vegetation Segmentation Challenge (DSN × HOT)  
**Repository:** `nbf-greenscape-geoai-dsn`  
**Maintainer:** NICEBOLDFIRM NIG LTD / NICEBOLDFIRM ROYAL COMMUNICATIONS  

---

## 1. Challenge Overview & Pipeline Architecture

This repository implements an end-to-end Python pipeline that ingests **RGB drone imagery** (GeoTIFF) and produces **vectorized vegetation polygons** (GeoJSON / GeoPackage) for two target vegetation classes plus background:

- `0`: `background`
- `1`: `grassland`
- `2`: `tall_vegetation`

```text
RGB Drone GeoTIFF
   │
   ▼  (src/inference/inference_and_polygonize.py)
Sliding-Window Tiling (512×512, stride 384, 25% overlap)
   │
   ▼  (FP16 AMP on Tesla EC2 GPU)
SegFormer-B2 Semantic Segmentation
   │
   ▼  (2D Hann-window probability blending)
Seam-Free Class Probability Map → Argmax Mask
   │
   ▼  (rasterio.features.shapes + make_valid + Douglas-Peucker)
Simplified Vector Polygons (GeoJSON / GeoPackage)
   │
   ▼  (src/postprocess/evaluate_polygons.py)
fAIr Polygon Metrics & Vertex-Count Sweep
```

All hyperparameters, paths, and thresholds are centralized in [`configs/default.yaml`](../configs/default.yaml) and loaded via [`src/utils/config.py`](../src/utils/config.py).

---

## 2. Dataset Sourcing & Free/Open Licensing Compliance

In accordance with the challenge rules, only **publicly available datasets with free/open licensing** are permitted, and no raw datasets, weights, or credentials are committed to version control (enforced via `.gitignore`).

| Dataset | Modality / Resolution | License | Intended Role |
| :--- | :--- | :--- | :--- |
| **OpenAerialMap (OAM) / HOT** | RGB Drone / Aerial (cm-level) | CC-BY 4.0 / ODbL | Primary diverse-geography drone imagery |
| **OpenEarthMap** | RGB Aerial / High-Res | Open / Research | Cross-region land-cover pretraining & validation |
| **UAVid** | RGB UAV (4K) | CC-BY-NC-SA / Academic | Urban/peri-urban tree & vegetation cues |
| **RescueNet** | RGB UAV | Open / Academic | Post-disaster vegetation & ground separation |
| **LoveDA** | RGB High-Res | MIT / Open | Rural vs. urban domain-shift benchmarking |

> **Compliance Note:** Before final submission, verify the exact license of each dataset subset used in training and ensure any CC-BY attribution is preserved in the model card.

---

## 3. Pretrained Backbone Provenance & Training Design

- **Backbone:** `nvidia/segformer-b2-finetuned-ade-512-512` (Mix Transformer `MiT-B2` encoder + lightweight All-MLP decoder, ~27M parameters).
- **Why SegFormer-B2:**
  - Hierarchical multi-scale self-attention captures both fine-grained `grassland` texture and broader `tall_vegetation` canopy structure without positional-encoding interpolation artifacts.
  - Lightweight All-MLP decoder keeps inference fast on Tesla T4/L4/A10G EC2 GPUs.
- **Loss Function:** `CombinedSegLoss` in [`src/models/train_segformer.py`](../src/models/train_segformer.py) combines Weighted Cross-Entropy (`class_weights: [0.7, 1.1, 1.6]`) with Soft Dice Loss (`dice_weight: 0.5`), ignoring `255` (`IGNORE_INDEX`) border/nodata pixels.
- **Augmentations:**
  - **D4 Dihedral Symmetry:** Random 90° rotations and horizontal/vertical flips (physically valid for nadir drone imagery).
  - **Mild Radiometric Jitter:** Subtle brightness/contrast shifts (`gain ∈ [0.88, 1.12]`, `bias ∈ [-8, 8]`) to improve cross-sensor/lighting robustness without distorting green/brown vegetation spectral cues.

---

## 4. Geographic Generalizability & Spatial Cross-Validation

Random tile-level splits leak nearby overlapping tiles between train and validation, inflating mIoU and hiding geographic overfitting.

[`src/datasets/build_manifest.py`](../src/datasets/build_manifest.py) enforces **region/site-grouped splitting**:
- Supports `parent_dir`, `prefix`, `spatial_grid` (GeoTIFF centroid binning), and `auto` region assignment.
- Uses greedy largest-region-first bin packing across `n_folds` (default `5`) so all tiles from a site/region stay in the same fold.
- [`src/models/train_segformer.py`](../src/models/train_segformer.py) consumes `fold` / `split` columns directly (or falls back to `split_by_region`).

---

## 5. Evaluation Metrics & Polygonization Trade-offs

### Pixel-Level Metrics (`train_segformer.py`)
- **mIoU (Mean Jaccard):** Primary technical ranking metric.
- **Per-Class IoU:** Explicitly tracked for `grassland` and `tall_vegetation`.
- **Macro F1 / Dice & Per-Class F1:** Supporting balance metric.

### Polygon-Level Metrics (`evaluate_polygons.py`)
- **fAIr-style Metrics:** 1-to-1 greedy IoU matching (`iou_threshold: 0.5`) computing **Precision**, **Recall**, **F1**, **Mean Matched IoU**, and **Average Vertex Count**.
- **Polygonization Trade-offs:**
  - Raw `rasterio.features.shapes` outputs staircase-like pixel boundaries with excessive vertices.
  - [`src/inference/inference_and_polygonize.py`](../src/inference/inference_and_polygonize.py) applies `shapely.validation.make_valid`, filters noise below `min_area_map_units`, and simplifies with Douglas-Peucker (`simplify_tolerance`, `preserve_topology=True`).
  - [`src/postprocess/evaluate_polygons.py`](../src/postprocess/evaluate_polygons.py) sweeps `simplify_tolerances` (`[0.0, 0.1, 0.25, 0.5, 1.0, 2.0]`) to select the optimal F1 vs. vertex-count operating point.

---

## 6. Tesla EC2 GPU Deployment & Latency Notes

- **Target Instances:** AWS EC2 `g4dn.xlarge` (Tesla T4, 16 GB), `g5.xlarge` (A10G, 24 GB), or `g6.xlarge` (L4, 24 GB).
- **Optimizations Implemented:**
  - `torch.amp.autocast(dtype=torch.float16)` (`use_fp16: true`) for ~2× throughput on Tensor Cores.
  - Explicit CUDA warm-up pass before timing so initialization overhead does not skew latency logs.
  - Batched sliding-window inference (`batch_size: 4`, `tile_size: 512`, `stride: 384`) with 2D Hann-window blending.
- **Further Optimization Path:** Export best checkpoint to ONNX / TensorRT (`FP16`) if stricter per-tile latency budgets are required.
- **Hugging Face Submission Security:**
  - Never hardcode `HF_TOKEN` or commit `.env`.
  - Authenticate via `huggingface-cli login` or `HF_TOKEN` environment variable when pushing the private model repository and granting the DSN/HOT organizing team access.

---

## 7. Experimental Results & Remaining Gaps

### Benchmark Table (To Be Populated After EC2 Training)
| Experiment / Fold | Val mIoU | Grassland IoU | Tall Veg IoU | Macro F1 | fAIr Poly F1 | Avg Vertices | GPU ms/tile (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline SegFormer-B2 (Fold 0) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Remaining Gaps
1. **Dataset Acquisition & Manifest Generation:** Populate `data/images` and `data/masks` with licensed RGB drone tiles and run `python src/datasets/build_manifest.py`.
2. **Model Training & Spatial CV:** Run `python src/models/train_segformer.py --config configs/default.yaml` on a Tesla EC2 GPU across folds.
3. **Simplification Sweep & Latency Benchmarking:** Run `evaluate_polygons.py` on validation predictions vs. ground-truth vectors and record EC2 T4/L4 latency.
4. **Automated Unit Tests:** Add synthetic raster/polygon smoke tests for `build_manifest.py`, `inference_and_polygonize.py`, and `evaluate_polygons.py`.
5. **Private Hugging Face Repo Upload:** Push trained weights, config, and this technical report to the private HF repository and grant organizer access.
