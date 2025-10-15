#!/usr/bin/env python3
import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union

import numpy as np

# === Baseline mean vector (length must match number of measurements) ===
BASELINE_MEANS = np.array([0.14705646285148516, 0.027000908633663362, 0.018497014950495053, 0.020710737336633655, 0.06506034556435646, 0.029350836445544568, 0.027641600742574247, 0.018657104108910885, 0.020862027346534657, 0.06535567335643563, 0.029372474801980186])

# Heuristic key aliases for predictions & ground truth
PRED_KEYS = {"pred", "preds", "prediction", "predictions", "y_pred", "extracted"}
TRUE_KEYS = {"gt", "truth", "ground_truth", "target", "targets", "y_true", "label", "labels"}

def is_numeric_list(x: Any) -> bool:
    return isinstance(x, (list, tuple)) and all(isinstance(v, (int, float)) for v in x)

def numeric_list_from_dict(d: Dict[str, Any]) -> Optional[List[float]]:
    if not isinstance(d, dict) or not d:
        return None
    keys = list(d.keys())
    vals = [d[k] for k in keys]
    if not all(isinstance(v, (int, float)) for v in vals):
        return None
    m = [re.fullmatch(r"[mM](\d+)", str(k).strip()) for k in keys]
    if all(mi is not None for mi in m):
        items_sorted = sorted(d.items(), key=lambda kv: int(re.fullmatch(r"[mM](\d+)", str(kv[0]).strip()).group(1)))
        return [float(v) for _, v in items_sorted]
    return [float(v) for v in vals]

def try_extract_vector(candidate: Any) -> Optional[List[float]]:
    if is_numeric_list(candidate):
        return [float(x) for x in candidate]
    if isinstance(candidate, dict):
        maybe = numeric_list_from_dict(candidate)
        if maybe is not None:
            return maybe
    return None

def find_vec_by_keys(obj: Dict[str, Any], key_set: set) -> Optional[List[float]]:
    for k in obj.keys():
        key_norm = k.lower().strip()
        if key_norm in key_set:
            vec = try_extract_vector(obj[k])
            if vec is not None:
                return vec
    return None

def extract_pair(ex: Dict[str, Any]) -> Optional[Tuple[List[float], List[float]]]:
    pred = find_vec_by_keys(ex, PRED_KEYS)
    tru = find_vec_by_keys(ex, TRUE_KEYS)
    if pred is not None and tru is not None:
        return pred, tru
    for v in ex.values():
        if isinstance(v, dict):
            pred = find_vec_by_keys(v, PRED_KEYS)
            tru = find_vec_by_keys(v, TRUE_KEYS)
            if pred is not None and tru is not None:
                return pred, tru
    vector_entries: List[Tuple[str, List[float]]] = []
    for k, v in ex.items():
        vec = try_extract_vector(v)
        if vec is not None:
            vector_entries.append((k.lower(), vec))
    if len(vector_entries) >= 2:
        pred_like = [vec for (k, vec) in vector_entries if re.search(r"pred|extract", k)]
        true_like = [vec for (k, vec) in vector_entries if re.search(r"gt|truth|label|target", k)]
        if pred_like and true_like:
            return pred_like[0], true_like[0]
    return None

def find_subject(ex: Dict[str, Any]) -> Optional[str]:
    if isinstance(ex, dict):
        if "subject" in ex and isinstance(ex["subject"], str):
            return ex["subject"]
        for v in ex.values():
            if isinstance(v, dict) and "subject" in v and isinstance(v["subject"], str):
                return v["subject"]
    return None

def load_dataset(path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray, List[Optional[str]]]:
    preds: List[List[float]] = []
    trues: List[List[float]] = []
    subjects: List[Optional[str]] = []

    def handle_obj(obj: Dict[str, Any]):
        pair = extract_pair(obj)
        if pair is None:
            return False
        p, t = pair
        preds.append(p)
        trues.append(t)
        subjects.append(find_subject(obj))
        return True

    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                try:
                    arr = json.loads(line)
                    if isinstance(arr, list):
                        for item in arr:
                            if isinstance(item, dict):
                                ok = handle_obj(item)
                                if not ok:
                                    print(f"[warn] Could not extract pred/gt from array item; skipping.")
                        break
                except Exception:
                    raise
                continue
            if not isinstance(obj, dict):
                print(f"[warn] Non-dict JSON object at line {ln}; skipping.")
                continue
            if not handle_obj(obj):
                print(f"[warn] Could not extract pred/gt at line {ln}; skipping.")

    if not preds:
        raise ValueError("No (pred, gt) pairs could be extracted from the file.")

    P = np.array(preds, dtype=float)
    T = np.array(trues, dtype=float)
    if P.shape != T.shape:
        raise ValueError(f"Pred and GT shapes differ: preds {P.shape} vs trues {T.shape}")
    return P, T, subjects

def mse_per_measurement(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.mean((P - T) ** 2, axis=0)

def mse_per_sample(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.mean((P - T) ** 2, axis=1)

def overall_mse(P: np.ndarray, T: np.ndarray) -> float:
    return float(np.mean((P - T) ** 2))

def format_table(headers: List[str], rows: List[List[Any]], col_width: int = 12) -> str:
    def fmt(x):
        if isinstance(x, float):
            return f"{x:.6f}"
        return str(x)
    widths = [max(len(h), col_width) for h in headers]
    out = []
    out.append(" | ".join(h.ljust(w) for h, w in zip(headers, widths)))
    out.append("-|-".join("-" * w for w in widths))
    for r in rows:
        out.append(" | ".join(fmt(c).ljust(w) for c, w in zip(r, widths)))
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser(description="Compute per-measurement, per-sample, and per-sample×feature metrics vs baseline.")
    ap.add_argument("jsonl", type=Path, help="Path to JSONL (or JSON lines) file with predicted and ground truth vectors.")
    ap.add_argument("--names", type=str, default="", help="Comma-separated measurement names (optional).")
    args = ap.parse_args()

    P, T, subjects = load_dataset(args.jsonl)

    n_samples, n_meas = P.shape
    if len(BASELINE_MEANS) != n_meas:
        raise ValueError(f"Baseline mean length {len(BASELINE_MEANS)} != number of measurements {n_meas}")

    if args.names:
        names = [s.strip() for s in args.names.split(",")]
        if len(names) != n_meas:
            raise ValueError("--names length does not match number of measurements")
    else:
        names = [f"m{i}" for i in range(n_meas)]

    # Sample names from 'subject' (fallback to s{i})
    if all(isinstance(s, str) and s for s in subjects) and len(subjects) == n_samples:
        sample_names = list(subjects)
    else:
        sample_names = [f"s{i}" for i in range(n_samples)]

    # Model vs Baseline
    mse_model = mse_per_measurement(P, T)
    overall_model = overall_mse(P, T)

    B = np.tile(np.array(BASELINE_MEANS, dtype=float), (n_samples, 1))
    mse_baseline = mse_per_measurement(B, T)
    overall_baseline = overall_mse(B, T)

    delta = mse_baseline - mse_model
    pct_improve = np.where(mse_baseline > 0, 100.0 * delta / mse_baseline, np.nan)
    contribution = mse_model / (mse_model.sum() + 1e-12)

    # Summaries
    print(f"\nLoaded: {n_samples} samples × {n_meas} measurements")
    print("\n=== Overall MSE ===")
    diff = overall_baseline - overall_model
    pct = (diff / overall_baseline) * 100.0 if overall_baseline > 0 else math.nan
    print(f"Model overall MSE   : {overall_model:.6f}")
    print(f"Baseline overall MSE: {overall_baseline:.6f}")
    print(f"Δ vs baseline       : {diff:+.6f}  ({pct:+.2f}% better if positive)")

    # Per-measurement table
    headers = ["measure", "MSE(model)", "MSE(base)", "Δ(base-model)", "% improve", "share of err"]
    rows = []
    for i in range(n_meas):
        rows.append([names[i], float(mse_model[i]), float(mse_baseline[i]), float(delta[i]), float(pct_improve[i]), float(contribution[i])])

    def _idx(name: str) -> int:
        m = re.search(r"\d+", name)
        return int(m.group(0)) if m else float("inf")
    rows_sorted = sorted(rows, key=lambda r: _idx(r[0]))
    print("\n=== Per-measurement MSE (sorted by measurement index) ===")
    print(format_table(headers, rows_sorted))

    rows_sorted_by_share = sorted(rows, key=lambda r: r[5], reverse=True)
    top_k = min(5, n_meas)
    print(f"\n=== Top {top_k} measurements driving model error (by share) ===")
    print(format_table(headers, rows_sorted_by_share[:top_k]))

    worse = [r for r in rows if r[3] < 0]
    if worse:
        worse_sorted = sorted(worse, key=lambda r: r[3])
        print("\n=== Measurements where model is WORSE than baseline (Δ < 0) ===")
        print(format_table(headers, worse_sorted))
    else:
        print("\nModel is better than baseline on all measurements. 🎉")

    # ============
    # Per-sample
    # ============
    mse_model_sample = mse_per_sample(P, T)
    mse_base_sample  = mse_per_sample(B, T)
    delta_sample     = mse_base_sample - mse_model_sample
    pct_improve_s    = np.where(mse_base_sample > 0, 100.0 * delta_sample / mse_base_sample, np.nan)

    headers_s = ["sample (subject)", "MSE(model)", "MSE(base)", "Δ(base-model)", "% improve"]
    rows_s = []
    for i in range(n_samples):
        rows_s.append([sample_names[i], float(mse_model_sample[i]), float(mse_base_sample[i]), float(delta_sample[i]), float(pct_improve_s[i])])

    rows_s_by_model = sorted(rows_s, key=lambda r: r[1], reverse=True)
    top_k_s = min(10, n_samples)
    print(f"\n=== Per-sample MSE (top {top_k_s} hardest by model MSE) ===")
    print(format_table(headers_s, rows_s_by_model[:top_k_s]))

    worse_s = [r for r in rows_s if r[3] < 0]
    if worse_s:
        worse_s_sorted = sorted(worse_s, key=lambda r: r[3])
        print("\n=== Samples where model is WORSE than baseline (Δ < 0) ===")
        print(format_table(headers_s, worse_s_sorted[:top_k_s]))
    else:
        print("\nModel is better than baseline on all samples. 🎉")

    # =====================================================
    # NEW: Per-sample × per-feature detailed breakdown
    # =====================================================
    # Elementwise errors & squared errors
    err = P - T                       # (n_samples, n_meas)
    se_model = err ** 2               # model squared error elementwise
    se_base  = (B - T) ** 2           # baseline squared error elementwise
    dse      = se_base - se_model     # ΔSE: positive -> model better
    pct_elem = np.where(se_base > 0, 100.0 * dse / se_base, np.nan)

    headers_sf = ["measure", "pred", "gt", "err", "SE(model)", "base", "SE(base)", "ΔSE", "% improve"]

    for i in range(n_samples):
        print(f"\n=== Sample {sample_names[i]}: per-feature details ===")
        rows_sf = []
        for j in range(n_meas):
            rows_sf.append([
                names[j],
                float(P[i, j]),
                float(T[i, j]),
                float(err[i, j]),
                float(se_model[i, j]),
                float(B[i, j]),
                float(se_base[i, j]),
                float(dse[i, j]),
                float(pct_elem[i, j]),
            ])
        # Sort within sample by descending ΔSE magnitude to highlight biggest wins/losses first
        rows_sf_sorted = sorted(rows_sf, key=lambda r: abs(r[7]), reverse=True)
        print(format_table(headers_sf, rows_sf_sorted))

if __name__ == "__main__":
    main()
