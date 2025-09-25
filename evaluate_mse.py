#!/usr/bin/env python3
import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union

import numpy as np

# === Baseline mean vector (length must match number of measurements) ===
BASELINE_MEANS = [
    0.14949, 0.027621, 0.018497, 0.020695, 0.066182,
    0.029727, 0.028564, 0.019113, 0.020347, 0.065908, 0.030412
]

# Heuristic key aliases for predictions & ground truth
PRED_KEYS = {"pred", "preds", "prediction", "predictions", "y_pred", "extracted"}
TRUE_KEYS = {"gt", "truth", "ground_truth", "target", "targets", "y_true", "label", "labels"}


def is_numeric_list(x: Any) -> bool:
    return isinstance(x, (list, tuple)) and all(isinstance(v, (int, float)) for v in x)


def numeric_list_from_dict(d: Dict[str, Any]) -> Optional[List[float]]:
    """
    If the dict looks like {name: number, ...} return values.
    - If ALL keys match m{int} (case-insensitive), return values sorted by that int.
    - Otherwise, preserve insertion order (py3.7+).
    Only if ALL values are numeric.
    """
    if not isinstance(d, dict) or not d:
        return None

    keys = list(d.keys())
    vals = [d[k] for k in keys]
    if not all(isinstance(v, (int, float)) for v in vals):
        return None

    # Detect m{i} pattern on all keys
    m = [re.fullmatch(r"[mM](\d+)", str(k).strip()) for k in keys]
    if all(mi is not None for mi in m):
        # sort by the numeric index
        items_sorted = sorted(d.items(), key=lambda kv: int(re.fullmatch(r"[mM](\d+)", str(kv[0]).strip()).group(1)))
        return [float(v) for _, v in items_sorted]

    # Fallback: keep original insertion order
    return [float(v) for v in vals]

def try_extract_vector(candidate: Any) -> Optional[List[float]]:
    """Try to coerce common structures into a numeric vector."""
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


def extract_pair(
    ex: Dict[str, Any]
) -> Optional[Tuple[List[float], List[float]]]:
    """
    Try to extract (pred_vec, true_vec) from a single example dict.
    Accepts:
      - {"pred": [...], "gt": [...]}
      - {"extracted": {...numbers...}, "ground_truth": {...numbers...}}
      - {"prediction": [...], "label": [...]}
      - Or nested under "result", "data", etc.
    """
    # 1) Flat, by alias keys
    pred = find_vec_by_keys(ex, PRED_KEYS)
    tru = find_vec_by_keys(ex, TRUE_KEYS)
    if pred is not None and tru is not None:
        return pred, tru

    # 2) Look for nested containers that hold both vectors
    for v in ex.values():
        if isinstance(v, dict):
            pred = find_vec_by_keys(v, PRED_KEYS)
            tru = find_vec_by_keys(v, TRUE_KEYS)
            if pred is not None and tru is not None:
                return pred, tru

    # 3) Heuristic: if there are exactly two vector-like entries, assume (pred, gt) based on key name
    vector_entries: List[Tuple[str, List[float]]] = []
    for k, v in ex.items():
        vec = try_extract_vector(v)
        if vec is not None:
            vector_entries.append((k.lower(), vec))
    if len(vector_entries) >= 2:
        # Prefer an entry with pred-like name as first
        pred_like = [vec for (k, vec) in vector_entries if re.search(r"pred|extract", k)]
        true_like = [vec for (k, vec) in vector_entries if re.search(r"gt|truth|label|target", k)]
        if pred_like and true_like:
            return pred_like[0], true_like[0]

    return None


def load_dataset(path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    preds: List[List[float]] = []
    trues: List[List[float]] = []

    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # try: some files may be a JSON array rather than JSONL
                try:
                    arr = json.loads(line)
                    if isinstance(arr, list):
                        for item in arr:
                            pair = extract_pair(item)
                            if pair is not None:
                                p, t = pair
                                preds.append(p)
                                trues.append(t)
                        break
                except Exception:
                    raise
                continue

            pair = extract_pair(obj)
            if pair is None:
                # gracefully skip but warn
                print(f"[warn] Could not extract pred/gt at line {ln}; skipping.")
                continue
            p, t = pair
            preds.append(p)
            trues.append(t)

    if not preds:
        raise ValueError("No (pred, gt) pairs could be extracted from the file.")

    P = np.array(preds, dtype=float)
    T = np.array(trues, dtype=float)
    if P.shape != T.shape:
        raise ValueError(f"Pred and GT shapes differ: preds {P.shape} vs trues {T.shape}")
    return P, T


def mse_per_measurement(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.mean((P - T) ** 2, axis=0)


def overall_mse(P: np.ndarray, T: np.ndarray) -> float:
    # average over all samples and measurements (equivalently: mean of per-measurement MSEs)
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
    ap = argparse.ArgumentParser(description="Compute per-measurement and overall MSE; compare to baseline means.")
    ap.add_argument("jsonl", type=Path, help="Path to JSONL (or JSON lines) file with predicted and ground truth vectors.")
    ap.add_argument("--names", type=str, default="", help="Comma-separated measurement names (optional).")
    args = ap.parse_args()

    P, T = load_dataset(args.jsonl)

    n_samples, n_meas = P.shape
    if len(BASELINE_MEANS) != n_meas:
        raise ValueError(f"Baseline mean length {len(BASELINE_MEANS)} != number of measurements {n_meas}")

    if args.names:
        names = [s.strip() for s in args.names.split(",")]
        if len(names) != n_meas:
            raise ValueError("--names length does not match number of measurements")
    else:
        names = [f"m{i}" for i in range(n_meas)]

    # Model MSEs
    mse_model = mse_per_measurement(P, T)
    overall_model = overall_mse(P, T)

    # Baseline (constant means)
    B = np.tile(np.array(BASELINE_MEANS, dtype=float), (n_samples, 1))
    mse_baseline = mse_per_measurement(B, T)
    overall_baseline = overall_mse(B, T)

    # Deltas & contributions
    delta = mse_baseline - mse_model  # + means model better than baseline
    pct_improve = np.where(mse_baseline > 0, 100.0 * delta / mse_baseline, np.nan)
    contribution = mse_model / (mse_model.sum() + 1e-12)  # fraction of model total MSE

    # Summaries
    print(f"\nLoaded: {n_samples} samples × {n_meas} measurements")
    print("\n=== Overall MSE ===")
    diff = overall_baseline - overall_model
    pct = (diff / overall_baseline) * 100.0 if overall_baseline > 0 else math.nan
    print(f"Model overall MSE   : {overall_model:.6f}")
    print(f"Baseline overall MSE: {overall_baseline:.6f}")
    print(f"Δ vs baseline       : {diff:+.6f}  ({pct:+.2f}% better if positive)")

    # Per-measurement table
    headers = [
        "measure",
        "MSE(model)",
        "MSE(base)",
        "Δ(base-model)",
        "% improve",
        "share of err"
    ]
    rows = []
    for i in range(n_meas):
        rows.append([
            names[i],
            float(mse_model[i]),
            float(mse_baseline[i]),
            float(delta[i]),
            float(pct_improve[i]),
            float(contribution[i]),
        ])
        
    args.sort = "index"  # default sorting

    # Choose sorting
    if args.sort == "delta":
        sort_key = lambda r: abs(r[3])
        reverse = True
        sort_label = "|Δ| vs baseline"
    elif args.sort == "index":
        def _idx(name: str) -> int:
            m = re.search(r"\d+", name)
            return int(m.group(0)) if m else float("inf")
        sort_key = lambda r: _idx(r[0])
        reverse = False
        sort_label = "measurement index (m{i})"
    else:  # name
        sort_key = lambda r: r[0]
        reverse = False
        sort_label = "measurement name (A→Z)"

    rows_sorted = sorted(rows, key=sort_key, reverse=reverse)
    print(f"\n=== Per-measurement MSE (sorted by {sort_label}) ===")
    print(format_table(headers, rows_sorted))

    # Keep the "Top K driving error" and "WORSE than baseline" sections as-is
    rows_sorted_by_share = sorted(rows, key=lambda r: r[5], reverse=True)
    top_k = min(5, n_meas)
    print(f"\n=== Top {top_k} measurements driving model error (by share) ===")
    print(format_table(headers, rows_sorted_by_share[:top_k]))

    worse = [r for r in rows if r[3] < 0]
    if worse:
        worse_sorted = sorted(worse, key=lambda r: r[3])  # most negative first
        print("\n=== Measurements where model is WORSE than baseline (Δ < 0) ===")
        print(format_table(headers, worse_sorted))
    else:
        print("\nModel is better than baseline on all measurements. 🎉")



if __name__ == "__main__":
    main()
