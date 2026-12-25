"""Evaluate predicted vegetation polygons against ground truth using fAIr-style metrics."""

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.validation import make_valid

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config


def count_vertices(geom) -> int:
    if geom is None or geom.is_empty:
        return 0
    if geom.geom_type == "Polygon":
        return len(geom.exterior.coords) + sum(len(r.coords) for r in geom.interiors)
    if geom.geom_type == "MultiPolygon":
        return sum(
            len(p.exterior.coords) + sum(len(r.coords) for r in p.interiors)
            for p in geom.geoms
        )
    return 0


def prepare_polygons(gdf: gpd.GeoDataFrame, min_area: float, class_column: str) -> gpd.GeoDataFrame:
    if len(gdf) == 0:
        return gdf.copy()

    cleaned = gdf.copy()
    cleaned["geometry"] = cleaned["geometry"].apply(
        lambda g: make_valid(g) if (g is not None and not g.is_valid) else g
    )
    cleaned = cleaned[cleaned["geometry"].notna() & ~cleaned["geometry"].is_empty].copy()
    cleaned = cleaned[cleaned["geometry"].geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if min_area > 0:
        cleaned = cleaned[cleaned.geometry.area >= min_area].copy()

    if class_column not in cleaned.columns:
        cleaned[class_column] = "vegetation"
    cleaned[class_column] = cleaned[class_column].astype(str)
    return cleaned.reset_index(drop=True)


def evaluate_polygon_set(
    pred_gdf: gpd.GeoDataFrame,
    gt_gdf: gpd.GeoDataFrame,
    iou_threshold: float,
) -> dict:
    """Compute fAIr-style 1-to-1 greedy IoU-matched polygon precision, recall, F1, and vertex stats."""
    pred_count = len(pred_gdf)
    gt_count = len(gt_gdf)

    pred_verts = [count_vertices(g) for g in pred_gdf.geometry] if pred_count else []
    gt_verts = [count_vertices(g) for g in gt_gdf.geometry] if gt_count else []

    avg_verts_pred = float(np.mean(pred_verts)) if pred_verts else 0.0
    median_verts_pred = float(np.median(pred_verts)) if pred_verts else 0.0
    total_verts_pred = int(sum(pred_verts))
    avg_verts_gt = float(np.mean(gt_verts)) if gt_verts else 0.0
    vertex_ratio = (avg_verts_pred / avg_verts_gt) if avg_verts_gt > 0 else 0.0

    if pred_count == 0 or gt_count == 0:
        return {
            "tp": 0,
            "fp": pred_count,
            "fn": gt_count,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "mean_matched_iou": 0.0,
            "pred_count": pred_count,
            "gt_count": gt_count,
            "avg_vertices_pred": round(avg_verts_pred, 2),
            "median_vertices_pred": round(median_verts_pred, 2),
            "total_vertices_pred": total_verts_pred,
            "avg_vertices_gt": round(avg_verts_gt, 2),
            "vertex_ratio": round(vertex_ratio, 3),
        }

    gt_sindex = gt_gdf.sindex
    candidates: list[tuple[float, int, int]] = []

    for p_idx, p_geom in enumerate(pred_gdf.geometry):
        possible_gt = list(gt_sindex.intersection(p_geom.bounds))
        for g_idx in possible_gt:
            g_geom = gt_gdf.geometry.iloc[g_idx]
            inter_area = p_geom.intersection(g_geom).area
            if inter_area <= 0:
                continue
            union_area = p_geom.area + g_geom.area - inter_area
            if union_area <= 0:
                continue
            iou = inter_area / union_area
            if iou >= iou_threshold:
                candidates.append((iou, p_idx, g_idx))

    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_pred: set[int] = set()
    matched_gt: set[int] = set()
    matched_ious: list[float] = []

    for iou, p_idx, g_idx in candidates:
        if p_idx not in matched_pred and g_idx not in matched_gt:
            matched_pred.add(p_idx)
            matched_gt.add(g_idx)
            matched_ious.append(iou)

    tp = len(matched_ious)
    fp = pred_count - tp
    fn = gt_count - tp
    precision = tp / pred_count if pred_count > 0 else 0.0
    recall = tp / gt_count if gt_count > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_matched_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "pred_count": pred_count,
        "gt_count": gt_count,
        "avg_vertices_pred": round(avg_verts_pred, 2),
        "median_vertices_pred": round(median_verts_pred, 2),
        "total_vertices_pred": total_verts_pred,
        "avg_vertices_gt": round(avg_verts_gt, 2),
        "vertex_ratio": round(vertex_ratio, 3),
    }


def evaluate_with_per_class(
    pred_gdf: gpd.GeoDataFrame,
    gt_gdf: gpd.GeoDataFrame,
    iou_threshold: float,
    class_column: str,
) -> dict:
    overall = evaluate_polygon_set(pred_gdf, gt_gdf, iou_threshold)
    classes = sorted(set(pred_gdf[class_column].unique()).union(set(gt_gdf[class_column].unique())))
    per_class = {}
    for cls in classes:
        p_sub = pred_gdf[pred_gdf[class_column] == cls].reset_index(drop=True)
        g_sub = gt_gdf[gt_gdf[class_column] == cls].reset_index(drop=True)
        per_class[cls] = evaluate_polygon_set(p_sub, g_sub, iou_threshold)
    return {"overall": overall, "per_class": per_class}


def simplify_predictions(pred_gdf: gpd.GeoDataFrame, tolerance: float, min_area: float) -> gpd.GeoDataFrame:
    if tolerance <= 0 or len(pred_gdf) == 0:
        return pred_gdf.copy()
    simp = pred_gdf.copy()
    simp["geometry"] = simp["geometry"].simplify(tolerance, preserve_topology=True)
    simp = simp[simp["geometry"].notna() & ~simp["geometry"].is_empty].copy()
    if min_area > 0:
        simp = simp[simp.geometry.area >= min_area].copy()
    return simp.reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate polygon outputs with fAIr metrics and simplification sweep.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--pred", type=str, required=True, help="Predicted polygons (.geojson or .gpkg).")
    parser.add_argument("--gt", type=str, required=True, help="Ground-truth polygons (.geojson or .gpkg).")
    parser.add_argument("--iou-threshold", type=float, default=None, help="IoU threshold for TP matching.")
    parser.add_argument("--min-area", type=float, default=None, help="Minimum polygon area in map units.")
    parser.add_argument("--class-column", type=str, default=None, help="Class column name.")
    parser.add_argument("--tolerances", type=float, nargs="+", default=None, help="Simplification tolerances to sweep.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save JSON report.")
    parser.add_argument("--output-csv", type=str, default=None, help="Optional path to save CSV sweep table.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    eval_cfg = cfg.get("evaluation", {})

    iou_threshold = args.iou_threshold if args.iou_threshold is not None else float(eval_cfg.get("iou_threshold", 0.5))
    min_area = args.min_area if args.min_area is not None else float(eval_cfg.get("min_area_map_units", 1.5))
    class_column = args.class_column or str(eval_cfg.get("class_column", "class_name"))
    tolerances = args.tolerances or [float(t) for t in eval_cfg.get("simplify_tolerances", [0.0, 0.1, 0.25, 0.5, 1.0])]

    pred_raw = gpd.read_file(args.pred)
    gt_raw = gpd.read_file(args.gt)

    if gt_raw.crs is not None and pred_raw.crs is not None and pred_raw.crs != gt_raw.crs:
        pred_raw = pred_raw.to_crs(gt_raw.crs)

    pred_gdf = prepare_polygons(pred_raw, min_area=min_area, class_column=class_column)
    gt_gdf = prepare_polygons(gt_raw, min_area=min_area, class_column=class_column)

    sweep_results = []
    for tol in tolerances:
        simp_pred = simplify_predictions(pred_gdf, tolerance=tol, min_area=min_area)
        metrics = evaluate_with_per_class(simp_pred, gt_gdf, iou_threshold=iou_threshold, class_column=class_column)
        row = {"tolerance": tol, **metrics["overall"], "per_class": metrics["per_class"]}
        sweep_results.append(row)

    best_row = max(sweep_results, key=lambda r: (r["f1"], -r["avg_vertices_pred"]))

    print("\n=== fAIr Polygon Evaluation & Simplification Sweep ===")
    print(f"Pred: {args.pred} ({len(pred_gdf)} polys) | GT: {args.gt} ({len(gt_gdf)} polys) | IoU>={iou_threshold}")
    header = f"{'Tol':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'mIoU':>6} | {'AvgVerts':>8} | {'Pred/GT':>9}"
    print(header)
    print("-" * len(header))
    for r in sweep_results:
        marker = " *" if r["tolerance"] == best_row["tolerance"] else ""
        print(
            f"{r['tolerance']:>6.2f} | {r['precision']:>6.4f} | {r['recall']:>6.4f} | {r['f1']:>6.4f} | "
            f"{r['mean_matched_iou']:>6.4f} | {r['avg_vertices_pred']:>8.2f} | "
            f"{r['pred_count']:>4}/{r['gt_count']:<4}{marker}"
        )

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pred": args.pred,
            "gt": args.gt,
            "iou_threshold": iou_threshold,
            "min_area": min_area,
            "best_tolerance": best_row["tolerance"],
            "sweep": sweep_results,
        }
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if args.output_csv:
        out_csv = Path(args.output_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        flat_rows = [{k: v for k, v in r.items() if k != "per_class"} for r in sweep_results]
        pd.DataFrame(flat_rows).to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
