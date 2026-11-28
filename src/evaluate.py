"""Standalone evaluation script for Image2PlantArchitecture.

Extracts and reproduces the evaluation analyses from src/paper_figures.ipynb:
1. --run_emd: Organ parameter distributions (1D Wasserstein distance) and organ count metrics.
2. --run_traits: Helios-simulated bulk plant traits (height, stem height, leaf count, leaf area,
   and 10-bin leaf inclination angle distribution) via CowpeaSimulator (-stats_only).
3. --run_baseline: ViT feature + image-metadata LinearRegression baseline comparison.
"""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wasserstein_distance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from linked_xml_to_recursive_xml import linked_to_recursive
from string_to_xml_to_vec import xml2vec


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    return obj


def find_matched_xml_pairs(
    pred_dir: str,
    gt_dir: str,
    pred_suffix: str = ".xml",
    gt_suffix: str = ".xml",
    max_samples: Optional[int] = None,
) -> List[Tuple[str, str, str]]:
    """Find matched (sample_id, gt_xml_path, pred_xml_path) pairs."""
    pred_files = {
        f[: -len(pred_suffix)]: os.path.join(pred_dir, f)
        for f in sorted(os.listdir(pred_dir))
        if f.endswith(pred_suffix)
    }
    gt_files = {
        f[: -len(gt_suffix)]: os.path.join(gt_dir, f)
        for f in sorted(os.listdir(gt_dir))
        if f.endswith(gt_suffix)
    }
    common_ids = sorted(set(pred_files.keys()) & set(gt_files.keys()))
    if max_samples is not None and max_samples > 0:
        common_ids = common_ids[:max_samples]
    return [(sid, gt_files[sid], pred_files[sid]) for sid in common_ids]


def load_plant_vectors(xml_paths: List[str]) -> Tuple[List[List[List[float]]], List[int]]:
    """Parse XML files into plant architecture vector arrays, returning valid indices."""
    plant_array: List[List[List[float]]] = []
    valid_indices: List[int] = []
    for idx, xml_path in enumerate(tqdm(xml_paths, desc="Parsing XMLs")):
        try:
            tree = ET.parse(xml_path)
            root = linked_to_recursive(tree.getroot())
            if len(root) > 0 and root[0].tag in ("plant", "plant_instance"):
                plant_instance = root[0]
            else:
                plant_instance = root
            plant_instance_array: List[List[float]] = []
            xml2vec(plant_instance, plant_instance_array)
            if plant_instance_array:
                plant_array.append(plant_instance_array)
                valid_indices.append(idx)
        except Exception as e:
            print(f"Warning: Failed to parse {xml_path}: {e}")
    return plant_array, valid_indices


def extract_params(
    plant_array: List[List[List[float]]], include_first_shoot: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract organ-level parameter matrices from parsed plant vectors."""
    all_shoot_params = []
    all_internode_params = []
    all_petiole_params = []
    all_leaf_params = []
    for plant_vecs in plant_array:
        shoot_index = 0
        for vec in plant_vecs:
            organ_type = vec[1]
            if organ_type == 0:
                if (shoot_index == 0 and include_first_shoot) or shoot_index > 0:
                    all_shoot_params.append(vec[2:])
                shoot_index += 1
            elif organ_type == 1:
                all_internode_params.append(vec[2:])
            elif organ_type == 2:
                all_petiole_params.append(vec[2:])
            elif organ_type == 3:
                all_leaf_params.append(vec[2:])
    return (
        np.array(all_shoot_params, dtype=float) if all_shoot_params else np.empty((0, 5)),
        np.array(all_internode_params, dtype=float) if all_internode_params else np.empty((0, 4)),
        np.array(all_petiole_params, dtype=float) if all_petiole_params else np.empty((0, 5)),
        np.array(all_leaf_params, dtype=float) if all_leaf_params else np.empty((0, 4)),
    )


def compare_distributions_different_lengths(gt_data: np.ndarray, est_data: np.ndarray) -> Dict[str, Any]:
    """Compare two 1D parameter distributions using Wasserstein distance."""
    gt_clean = gt_data[~np.isnan(gt_data)] if len(gt_data) > 0 else np.array([])
    est_clean = est_data[~np.isnan(est_data)] if len(est_data) > 0 else np.array([])

    if len(gt_clean) < 5 or len(est_clean) < 5:
        return {
            "agreement": False,
            "p_value": 0.0,
            "test_used": "insufficient_data",
            "wasserstein_distance": float("inf"),
            "wasserstein_normalized": 1.0,
            "gt_samples": int(len(gt_clean)),
            "est_samples": int(len(est_clean)),
        }

    w_distance = float(wasserstein_distance(gt_clean, est_clean))
    data_range = float(max(np.max(gt_clean), np.max(est_clean)) - min(np.min(gt_clean), np.min(est_clean)))
    if data_range > 0:
        w_norm = w_distance / data_range
        agreement = w_norm < 0.05
    else:
        w_norm = 0.0
        agreement = True

    return {
        "gt_samples": int(len(gt_clean)),
        "est_samples": int(len(est_clean)),
        "wasserstein_distance": w_distance,
        "wasserstein_normalized": w_norm,
        "wasserstein_agreement": agreement,
        "agreement": agreement,
        "test_used": "wasserstein_distance",
        "p_value": max(0.0, 1.0 - w_norm),
    }


def calc_organ_numbers_fast(plant_array: List[List[List[float]]]) -> List[Dict[str, int]]:
    """Count shoots, internodes, petioles, and leaves per plant."""
    total_result = []
    for plant_vec in plant_array:
        organ_types = [int(x[1]) for x in plant_vec]
        counts = Counter(organ_types)
        max_organ = max(organ_types) if organ_types else 0
        total_result.append(
            {
                "num_shoots": counts.get(0, 0),
                "num_nodes": counts.get(1, 0),
                "num_petioles": counts.get(2, 0),
                "num_leaves": sum(counts.get(i, 0) for i in range(3, max_organ + 1)),
            }
        )
    return total_result


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, metric_name: str) -> Optional[Dict[str, Any]]:
    """Compute RMSE, MAE, R2, and MAPE filtering out NaNs and -1 sentinel values."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid_mask = ~np.isnan(y_true) & ~np.isnan(y_pred) & (y_true != -1) & (y_pred != -1)
    y_true_clean = y_true[valid_mask]
    y_pred_clean = y_pred[valid_mask]
    if len(y_true_clean) == 0:
        return None

    rmse = float(np.sqrt(mean_squared_error(y_true_clean, y_pred_clean)))
    mae = float(mean_absolute_error(y_true_clean, y_pred_clean))
    r2 = float(r2_score(y_true_clean, y_pred_clean)) if len(y_true_clean) > 1 else 0.0
    mape = float(np.mean(np.abs((y_true_clean - y_pred_clean) / np.maximum(np.abs(y_true_clean), 1e-8))) * 100.0)
    return {
        "metric": metric_name,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
        "n_samples": int(len(y_true_clean)),
    }


def run_emd_evaluation(pairs: List[Tuple[str, str, str]]) -> Dict[str, Any]:
    """Compute organ parameter Wasserstein distances and organ count accuracy."""
    gt_paths = [p[1] for p in pairs]
    pred_paths = [p[2] for p in pairs]

    gt_raw, gt_valid = load_plant_vectors(gt_paths)
    pred_raw, pred_valid = load_plant_vectors(pred_paths)

    gt_map = {idx: arr for idx, arr in zip(gt_valid, gt_raw)}
    pred_map = {idx: arr for idx, arr in zip(pred_valid, pred_raw)}
    common_indices = sorted(set(gt_map.keys()) & set(pred_map.keys()))

    if not common_indices:
        raise RuntimeError("No valid matched GT/prediction XML pairs could be parsed for EMD evaluation.")

    gt_plant_array = [gt_map[i] for i in common_indices]
    est_plant_array = [pred_map[i] for i in common_indices]

    gt_shoot, gt_internode, gt_petiole, gt_leaf = extract_params(gt_plant_array, include_first_shoot=False)
    est_shoot, est_internode, est_petiole, est_leaf = extract_params(est_plant_array, include_first_shoot=False)
    gt_total_shoot, _, _, _ = extract_params(gt_plant_array, include_first_shoot=True)
    est_total_shoot, _, _, _ = extract_params(est_plant_array, include_first_shoot=True)

    gt_base_pitch = np.array([x[0][2] for x in gt_plant_array], dtype=float)
    est_base_pitch = np.array([x[0][2] for x in est_plant_array], dtype=float)
    gt_base_yaw = np.array([x[0][3] for x in gt_plant_array], dtype=float)
    est_base_yaw = np.array([x[0][3] for x in est_plant_array], dtype=float)
    gt_base_roll = np.array([x[0][4] for x in gt_plant_array], dtype=float)
    est_base_roll = np.array([x[0][4] for x in est_plant_array], dtype=float)
    gt_plant_age = np.array([x[0][5] for x in gt_plant_array], dtype=float)
    est_plant_age = np.array([x[0][5] for x in est_plant_array], dtype=float)

    def col(arr: np.ndarray, c: int) -> np.ndarray:
        return arr[:, c] if len(arr) > 0 else np.array([], dtype=float)

    params = [
        ("uni_shoot_pitch_deg", gt_base_pitch, est_base_pitch),
        ("uni_shoot_yaw_deg", gt_base_yaw, est_base_yaw),
        ("uni_shoot_roll_deg", gt_base_roll, est_base_roll),
        ("tri_shoot_pitch_deg", col(gt_shoot, 0), col(est_shoot, 0)),
        ("tri_shoot_yaw_deg", col(gt_shoot, 1), col(est_shoot, 1)),
        ("tri_shoot_roll_deg", col(gt_shoot, 2), col(est_shoot, 2)),
        ("shoot_type", col(gt_total_shoot, 4), col(est_total_shoot, 4)),
        ("plant_age_days", gt_plant_age, est_plant_age),
        ("internode_length_m", col(gt_internode, 0), col(est_internode, 0)),
        ("internode_radius_m", col(gt_internode, 1), col(est_internode, 1)),
        ("internode_pitch_deg", col(gt_internode, 2), col(est_internode, 2)),
        ("phyllotactic_angle_deg", col(gt_internode, 3), col(est_internode, 3)),
        ("petiole_length_m", col(gt_petiole, 0), col(est_petiole, 0)),
        ("petiole_radius_m", col(gt_petiole, 1), col(est_petiole, 1)),
        ("petiole_pitch_deg", col(gt_petiole, 2), col(est_petiole, 2)),
        ("petiole_curvature_m_inv", col(gt_petiole, 3), col(est_petiole, 3)),
        ("leaflet_scale", col(gt_petiole, 4), col(est_petiole, 4)),
        ("leaf_scale", col(gt_leaf, 0), col(est_leaf, 0)),
        ("leaf_pitch_deg", col(gt_leaf, 1), col(est_leaf, 1)),
        ("leaf_yaw_deg", col(gt_leaf, 2), col(est_leaf, 2)),
        ("leaf_roll_deg", col(gt_leaf, 3), col(est_leaf, 3)),
    ]

    wasserstein_summary: Dict[str, Any] = {}
    print("\n" + "=" * 75)
    print("ORGAN PARAMETER WASSERSTEIN DISTANCE SUMMARY")
    print("=" * 75)
    for name, gt_arr, est_arr in params:
        res = compare_distributions_different_lengths(gt_arr, est_arr)
        wasserstein_summary[name] = res
        print(
            f"{name:<28} | WD: {res['wasserstein_distance']:9.4f} | "
            f"Norm: {res['wasserstein_normalized']:6.3f} | "
            f"{'SIMILAR' if res['agreement'] else 'DIFFERENT'}"
        )

    gt_counts = calc_organ_numbers_fast(gt_plant_array)
    est_counts = calc_organ_numbers_fast(est_plant_array)
    organ_count_metrics: Dict[str, Any] = {}
    print("\n" + "=" * 75)
    print("ORGAN COUNT METRICS")
    print("=" * 75)
    for key in ["num_shoots", "num_nodes", "num_petioles", "num_leaves"]:
        y_t = np.array([x[key] for x in gt_counts], dtype=float)
        y_p = np.array([x[key] for x in est_counts], dtype=float)
        m = calculate_regression_metrics(y_t, y_p, key)
        if m:
            organ_count_metrics[key] = m
            print(f"{key:<15} | RMSE: {m['rmse']:.4f} | MAE: {m['mae']:.4f} | R2: {m['r2']:.4f} | MAPE: {m['mape']:.2f}%")

    gt_tot = np.array([sum(x.values()) for x in gt_counts], dtype=float)
    est_tot = np.array([sum(x.values()) for x in est_counts], dtype=float)
    tot_m = calculate_regression_metrics(gt_tot, est_tot, "total_organs")
    if tot_m:
        organ_count_metrics["total_organs"] = tot_m
        print(
            f"{'total_organs':<15} | RMSE: {tot_m['rmse']:.4f} | MAE: {tot_m['mae']:.4f} | "
            f"R2: {tot_m['r2']:.4f} | MAPE: {tot_m['mape']:.2f}%"
        )

    return {
        "n_matched_plants": len(common_indices),
        "parameter_wasserstein": wasserstein_summary,
        "organ_counts": organ_count_metrics,
    }


def parse_simulator_output(output: str) -> Optional[Dict[str, Any]]:
    """Parse stdout from CowpeaSimulator -stats_only."""
    try:
        plant_height = float(re.search(r"Plant Height:\s*([\d.eE+-]+)", output).group(1))
        stem_height = float(re.search(r"Stem Height:\s*([\d.eE+-]+)", output).group(1))
        leaf_count = int(re.search(r"Leaf count:\s*(\d+)", output).group(1))

        leaf_area_match = re.search(r"Leaf area:\s*([\d.eE+-]+|-nan|nan|-inf|inf|-)", output, re.I)
        if leaf_area_match:
            leaf_area_str = leaf_area_match.group(1)
            if leaf_area_str == "-":
                leaf_area = -1.0
            else:
                val = float(leaf_area_str)
                leaf_area = -1.0 if (np.isnan(val) or np.isinf(val)) else val
        else:
            leaf_area = -1.0

        incl_match = re.search(r"Leaf inclination:\s*([^\n\r]+)", output)
        leaf_inclination = (
            [float(x) for x in incl_match.group(1).strip().split()] if incl_match else []
        )
        return {
            "Plant Height": plant_height,
            "Stem Height": stem_height,
            "Leaf Count": leaf_count,
            "Leaf Area": leaf_area,
            "Leaf Inclination": leaf_inclination,
        }
    except Exception:
        return None


def measure_xml_with_simulator(xml_path: str, simulator_bin: str) -> Optional[Dict[str, Any]]:
    """Run CowpeaSimulator -stats_only on one XML file."""
    abs_bin = os.path.abspath(simulator_bin)
    abs_xml = os.path.abspath(xml_path)
    sim_dir = os.path.dirname(abs_bin)
    result = subprocess.run(
        [abs_bin, "-stats_only", "-tile", "none", "-f", abs_xml],
        cwd=sim_dir,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return parse_simulator_output(result.stdout)


def normalize_leaf_angle_data(angle_list: Any, target_bins: int = 10) -> np.ndarray:
    """Normalize a 10-bin leaf inclination vector with safe padding/truncation."""
    if angle_list is None:
        return np.ones(target_bins, dtype=float) / target_bins
    if isinstance(angle_list, str):
        try:
            angle_list = ast.literal_eval(angle_list)
        except Exception:
            return np.ones(target_bins, dtype=float) / target_bins
    arr = np.asarray(angle_list, dtype=float)
    if arr.size == 0:
        return np.ones(target_bins, dtype=float) / target_bins
    arr = np.nan_to_num(arr, nan=0.0).flatten()
    if len(arr) == target_bins:
        return arr
    if len(arr) < target_bins:
        padded = np.zeros(target_bins, dtype=float)
        padded[: len(arr)] = arr
        return padded
    return arr[:target_bins]


def run_traits_evaluation(
    pairs: List[Tuple[str, str, str]],
    simulator_bin: str,
    output_dir: str,
    workers: int = 8,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Simulate GT and predicted XMLs via Helios and compute bulk trait metrics."""
    if not os.path.exists(simulator_bin):
        raise FileNotFoundError(
            f"Simulator binary not found at {simulator_bin}. Build CowpeaSimulator first."
        )

    rows: List[Dict[str, Any]] = []

    def _eval_pair(item: Tuple[str, str, str]) -> Dict[str, Any]:
        sid, gt_xml, pred_xml = item
        gt_m = measure_xml_with_simulator(gt_xml, simulator_bin)
        pred_m = measure_xml_with_simulator(pred_xml, simulator_bin)
        entry: Dict[str, Any] = {"File": sid}
        if gt_m:
            for k, v in gt_m.items():
                entry[f"{k}_gt"] = v
        if pred_m:
            for k, v in pred_m.items():
                entry[f"{k}_pred"] = v
        return entry

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_eval_pair, p) for p in pairs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Simulating Helios traits"):
            rows.append(fut.result())

    df = pd.DataFrame(rows).sort_values("File").reset_index(drop=True)
    csv_path = os.path.join(output_dir, "traits_comparison.csv")
    df.to_csv(csv_path, index=False)

    trait_summary: Dict[str, Any] = {}
    print("\n" + "=" * 75)
    print("HELIOS-SIMULATED BULK TRAIT METRICS")
    print("=" * 75)
    for col_base in ["Plant Height", "Stem Height", "Leaf Count", "Leaf Area"]:
        gt_col = f"{col_base}_gt"
        pred_col = f"{col_base}_pred"
        if gt_col in df.columns and pred_col in df.columns:
            m = calculate_regression_metrics(df[gt_col].values, df[pred_col].values, col_base)
            if m:
                trait_summary[col_base] = m
                print(
                    f"{col_base:<15} | RMSE: {m['rmse']:.4f} | MAE: {m['mae']:.4f} | "
                    f"R2: {m['r2']:.4f} | MAPE: {m['mape']:.2f}% (n={m['n_samples']})"
                )

    if "Leaf Inclination_gt" in df.columns and "Leaf Inclination_pred" in df.columns:
        wds = []
        for gt_a, pred_a in zip(df["Leaf Inclination_gt"], df["Leaf Inclination_pred"]):
            if gt_a is None or pred_a is None:
                continue
            if isinstance(gt_a, float) and np.isnan(gt_a):
                continue
            if isinstance(pred_a, float) and np.isnan(pred_a):
                continue
            g = normalize_leaf_angle_data(gt_a)
            p = normalize_leaf_angle_data(pred_a)
            wds.append(float(wasserstein_distance(g, p)))
        if wds:
            trait_summary["Leaf Inclination WD"] = {
                "mean": float(np.mean(wds)),
                "std": float(np.std(wds)),
                "median": float(np.median(wds)),
                "min": float(np.min(wds)),
                "max": float(np.max(wds)),
                "n_samples": len(wds),
            }
            print(
                f"{'Leaf Incl. WD':<15} | Mean: {np.mean(wds):.4f} ± {np.std(wds):.4f} | "
                f"Median: {np.median(wds):.4f} (n={len(wds)})"
            )

    return df, trait_summary


def _resolve_image_path(images_dir: str, sample_id: str) -> Optional[str]:
    candidates = [
        f"{sample_id}.jpeg",
        f"{sample_id}.jpg",
        f"{sample_id}.png",
        f"{sample_id}_gt_render.jpg",
        f"{sample_id}_gt.jpeg",
        f"{sample_id}_gt_0.jpeg",
    ]
    for c in candidates:
        p = os.path.join(images_dir, c)
        if os.path.exists(p):
            return p
    return None


def run_baseline_evaluation(
    df: pd.DataFrame,
    images_dir: str,
    encoder_checkpoint: str = "facebook/dinov2-base",
    use_metadata: bool = True,
    train_split_ratio: float = 0.7,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train and evaluate the ViT + optional image-metadata LinearRegression baseline."""
    import cv2
    import torch
    from transformers import AutoImageProcessor, AutoModel
    from image_process import process_leaf_image

    df = df.copy()
    if "Leaf Area_pred" in df.columns:
        df = df[df["Leaf Area_pred"] != -1].reset_index(drop=True)

    image_paths: List[str] = []
    valid_indices: List[int] = []
    for idx, row in df.iterrows():
        img_p = _resolve_image_path(images_dir, str(row["File"]))
        if img_p is not None:
            image_paths.append(img_p)
            valid_indices.append(idx)

    if len(valid_indices) < 10:
        raise RuntimeError(
            f"Found only {len(valid_indices)} matching images in {images_dir}; cannot run baseline."
        )

    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n_train = int(len(df_valid) * train_split_ratio)
    train_idx = rng.choice(len(df_valid), size=n_train, replace=False)
    test_idx = np.setdiff1d(np.arange(len(df_valid)), train_idx)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(encoder_checkpoint)
    vit_model = AutoModel.from_pretrained(encoder_checkpoint).to(device)
    vit_model.eval()
    hidden_dim = getattr(vit_model.config, "hidden_size", 768)

    feats = []
    meta_feats = []
    for img_p in tqdm(image_paths, desc="Extracting ViT baseline features"):
        img = cv2.imread(img_p)
        if img is None:
            feats.append(np.zeros(hidden_dim, dtype=np.float32))
            meta_feats.append([0.0, 0.0, 0.0])
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = vit_model(**inputs)
            cls_feat = outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
        feats.append(cls_feat)
        if use_metadata:
            try:
                la, pw, ph, _, _ = process_leaf_image(img, normalize=True, debug=False, sqaure_crop=True)
                meta_feats.append([float(la), float(pw), float(ph)])
            except Exception:
                meta_feats.append([0.0, 0.0, 0.0])

    X = np.array(feats, dtype=np.float32)
    if use_metadata:
        X = np.hstack([X, np.array(meta_feats, dtype=np.float32)])

    X_train, X_test = X[train_idx], X[test_idx]
    df_test = df_valid.iloc[test_idx].reset_index(drop=True)

    baseline_results: Dict[str, Any] = {
        "encoder_checkpoint": encoder_checkpoint,
        "use_metadata": use_metadata,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "traits": {},
    }

    print("\n" + "=" * 75)
    print("VLM vs ViT+LR BASELINE COMPARISON")
    print("=" * 75)
    for col_base in ["Plant Height", "Leaf Count", "Leaf Area"]:
        gt_col, pred_col = f"{col_base}_gt", f"{col_base}_pred"
        y_train = df_valid[gt_col].iloc[train_idx].values.astype(float)
        valid_tr = ~np.isnan(y_train) & (y_train != -1)
        reg = LinearRegression()
        reg.fit(X_train[valid_tr], y_train[valid_tr])
        y_base_pred = reg.predict(X_test)

        y_test_gt = df_test[gt_col].values.astype(float)
        y_our_pred = df_test[pred_col].values.astype(float)

        our_m = calculate_regression_metrics(y_test_gt, y_our_pred, f"Our Model - {col_base}")
        base_m = calculate_regression_metrics(y_test_gt, y_base_pred, f"ViT+LR - {col_base}")
        baseline_results["traits"][col_base] = {"our_model": our_m, "baseline": base_m}
        if our_m and base_m:
            print(
                f"{col_base:<14} | Our R2={our_m['r2']:.4f}, MAPE={our_m['mape']:.1f}% | "
                f"Baseline R2={base_m['r2']:.4f}, MAPE={base_m['mape']:.1f}%"
            )

    if "Leaf Inclination_gt" in df_valid.columns:
        gt_angles = np.array([normalize_leaf_angle_data(x) for x in df_valid["Leaf Inclination_gt"]])
        angle_preds = []
        for bin_idx in range(10):
            y_bin = gt_angles[train_idx, bin_idx]
            reg = LinearRegression()
            reg.fit(X_train, y_bin)
            angle_preds.append(np.maximum(reg.predict(X_test), 0.0))
        angle_preds_arr = np.array(angle_preds).T
        row_sums = angle_preds_arr.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        angle_preds_arr = angle_preds_arr / row_sums

        base_wds = [
            float(wasserstein_distance(gt_angles[i], angle_preds_arr[j]))
            for j, i in enumerate(test_idx)
        ]
        our_wds = []
        if "Leaf Inclination_pred" in df_test.columns:
            for g, p in zip(df_test["Leaf Inclination_gt"], df_test["Leaf Inclination_pred"]):
                our_wds.append(float(wasserstein_distance(normalize_leaf_angle_data(g), normalize_leaf_angle_data(p))))
        p_val = None
        if our_wds and len(our_wds) == len(base_wds):
            _, p_val = ttest_rel(our_wds, base_wds)
        baseline_results["leaf_inclination_wd"] = {
            "our_mean_wd": float(np.mean(our_wds)) if our_wds else None,
            "baseline_mean_wd": float(np.mean(base_wds)),
            "paired_ttest_p": float(p_val) if p_val is not None else None,
        }

    return baseline_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone evaluation for Image2PlantArchitecture")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory with predicted XML files")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory with ground-truth XML files")
    parser.add_argument("--pred_suffix", type=str, default=".xml", help="Filename suffix for predicted XMLs")
    parser.add_argument("--gt_suffix", type=str, default=".xml", help="Filename suffix for ground-truth XMLs")
    parser.add_argument(
        "--simulator_bin",
        type=str,
        default=os.path.join(REPO_ROOT, "CowpeaSimulator", "build", "main"),
        help="Path to compiled CowpeaSimulator executable",
    )
    parser.add_argument("--output_dir", type=str, default="./eval_results", help="Output directory for evaluation files")
    parser.add_argument("--run_emd", action="store_true", help="Run organ parameter EMD and organ count analysis")
    parser.add_argument("--run_traits", action="store_true", help="Run Helios simulation bulk trait evaluation")
    parser.add_argument("--run_baseline", action="store_true", help="Run ViT + LinearRegression baseline comparison")
    parser.add_argument("--images_dir", type=str, default=None, help="Directory of input/rendered images for --run_baseline")
    parser.add_argument("--encoder_checkpoint", type=str, default="facebook/dinov2-base", help="ViT encoder for baseline")
    parser.add_argument("--no_metadata", action="store_true", help="Disable ExG/bounding-box metadata in baseline")
    parser.add_argument("--baseline_train_ratio", type=float, default=0.7, help="Train split ratio for linear baseline")
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers for Helios simulation")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on number of XML pairs to evaluate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if not (args.run_emd or args.run_traits or args.run_baseline):
        args.run_emd = True

    os.makedirs(args.output_dir, exist_ok=True)
    pairs = find_matched_xml_pairs(
        args.pred_dir,
        args.gt_dir,
        pred_suffix=args.pred_suffix,
        gt_suffix=args.gt_suffix,
        max_samples=args.max_samples,
    )
    if not pairs:
        raise RuntimeError(f"No matched XML pairs found between {args.pred_dir} and {args.gt_dir}")
    print(f"Found {len(pairs)} matched XML pairs.")

    summary: Dict[str, Any] = {
        "num_matched_pairs": len(pairs),
        "pred_dir": os.path.abspath(args.pred_dir),
        "gt_dir": os.path.abspath(args.gt_dir),
    }

    if args.run_emd:
        summary["emd_and_organ_counts"] = run_emd_evaluation(pairs)

    traits_df: Optional[pd.DataFrame] = None
    if args.run_traits:
        traits_df, summary["traits"] = run_traits_evaluation(
            pairs, simulator_bin=args.simulator_bin, output_dir=args.output_dir, workers=args.workers
        )

    if args.run_baseline:
        if traits_df is None:
            csv_path = os.path.join(args.output_dir, "traits_comparison.csv")
            if not os.path.exists(csv_path):
                raise RuntimeError("--run_baseline requires --run_traits or an existing traits_comparison.csv in --output_dir")
            traits_df = pd.read_csv(csv_path)
        if not args.images_dir:
            raise ValueError("--images_dir is required when --run_baseline is enabled")
        summary["baseline"] = run_baseline_evaluation(
            traits_df,
            images_dir=args.images_dir,
            encoder_checkpoint=args.encoder_checkpoint,
            use_metadata=not args.no_metadata,
            train_split_ratio=args.baseline_train_ratio,
            seed=args.seed,
        )

    summary_path = os.path.join(args.output_dir, "evaluation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(_to_json_safe(summary), f, indent=2)
    print(f"\nSaved evaluation summary to {summary_path}")


if __name__ == "__main__":
    main()
