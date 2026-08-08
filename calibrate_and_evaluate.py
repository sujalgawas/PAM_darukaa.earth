import os
import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from config import MODELS_DIR


# Columns that are identifiers, not features
NON_FEATURE_COLS = {
    "aviary_id", "aviary", "species", "species_norm", "species_display",
    "scientific_name", "common_name", "count", "is_target",
    "ground_truth_count", "source_csv_keys",
    # string/categorical columns that can't go into a regressor
    "adaptive_band_source",   # binary int, ok to include
}

STRING_COLS = {
    "aviary_id", "aviary", "species", "species_norm", "species_display",
    "scientific_name", "common_name", "source_csv_keys",
}


def get_numeric_feature_cols(df: pd.DataFrame,
                              prefer_cols: Optional[List[str]] = None) -> List[str]:
    """
    Auto-detect numeric feature columns from the feature table.

    Priority:
    1. If prefer_cols is given and those columns exist (and are numeric), use them.
    2. Otherwise use all numeric columns except identifier/string columns.

    Returns a list sorted so strong priors (n_detections, bout_count) appear first.
    """
    if prefer_cols:
        valid = [c for c in prefer_cols
                 if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if valid:
            return valid

    numeric = [c for c in df.columns
                if c not in STRING_COLS
                and pd.api.types.is_numeric_dtype(df[c])]

    priority = ["n_detections", "total_detections", "detection_rate_per_hour",
                 "confidence_weighted_rate", "bout_count", "bout_rate_per_hour",
                 "embedding_cluster_count_proxy", "distinct_caller_estimate"]
    first = [c for c in priority if c in numeric]
    rest = [c for c in numeric if c not in set(first)]
    return first + sorted(rest)


def ratio_baseline(X_single_col: np.ndarray, y: np.ndarray) -> dict:
    """
    Simplest possible calibration: population ~= mean(y / x) * x.
    """
    ratios = y / np.clip(X_single_col, 1, None)
    mean_ratio = float(ratios.mean())
    preds = mean_ratio * X_single_col
    preds = np.clip(preds, 0, None)
    mae = float(mean_absolute_error(y, preds))
    mape = float(mean_absolute_percentage_error(y, preds) * 100)
    return {"predictions": preds, "mae": mae, "mape": mape, "ratio": mean_ratio}


def loo_evaluate(X: np.ndarray, y: np.ndarray,
                  model_fn=None,
                  scale: bool = True) -> dict:
    """
    Leave-one-out CV. Returns per-fold predictions + summary metrics.

    With n as low as 2 (quelea, ibis), this degenerates to "fit on 1 point,
    predict the other" -- report this honestly in the write-up as a
    limitation, not a validated result.
    """
    if model_fn is None:
        model_fn = lambda: Ridge(alpha=1.0)

    loo = LeaveOneOut()
    preds = np.zeros_like(y, dtype=float)

    for train_idx, test_idx in loo.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr = y[train_idx]

        if scale:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

        model = model_fn()
        model.fit(X_tr, y_tr)
        raw_pred = model.predict(X_te)
        preds[test_idx] = np.clip(raw_pred, 0, None)

    mae = float(mean_absolute_error(y, preds))
    mape = float(mean_absolute_percentage_error(y, preds) * 100)
    return {"predictions": preds, "mae": mae, "mape": mape}


def fit_species_model(X: np.ndarray, y: np.ndarray,
                       scale: bool = True) -> Tuple:
    """
    Fit the final model on ALL dev data 
    
    Returns (model, scaler) — scaler is None if scale=False.
    """
    scaler = None
    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    model = Ridge(alpha=1.0)
    model.fit(X, y)
    return model, scaler


def save_model(model, scaler, species_norm: str, feature_cols: List[str],
               ratio: Optional[float] = None):
    """Persist a fitted model to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    try:
        import joblib
        model_path = os.path.join(MODELS_DIR, f"{species_norm.replace(' ', '_')}_model.pkl")
        joblib.dump({
            "model": model,
            "scaler": scaler,
            "feature_cols": feature_cols,
            "ratio": ratio,
        }, model_path)
        print(f"[calibrate] Model saved → {model_path}")
        return model_path
    
    except ImportError:
        print("[calibrate] joblib not available -- model not persisted (pip install joblib)")
    
    except ValueError:
        print("[calibrate] Invalid value encountered.")

    except Exception as e:
        print(f"[calibrate] Unexpected error: {e}")
    
    return None


def load_model(species_norm: str) -> Optional[dict]:
    """Load a previously saved model from disk."""
    model_path = os.path.join(MODELS_DIR, f"{species_norm.replace(' ', '_')}_model.pkl")
    if not os.path.exists(model_path):
        return None
    try:
        import joblib
        return joblib.load(model_path)
    except Exception as e:
        print(f"[calibrate] Failed to load model for {species_norm}: {e}")
        return None


def fit_per_species(feature_table: pd.DataFrame,
                    ground_truth: pd.DataFrame,
                    feature_cols: Optional[List[str]] = None,
                    save_models: bool = True) -> dict:
    """
    Fit and LOO-evaluate per-species models.

    feature_table : output of feature_extraction.build_feature_table
    ground_truth  : metadata/ground_truth.csv filtered to is_target == 1
    feature_cols  : columns to use as features (auto-detected if None)
    save_models   : persist fitted models for eval reuse

    Returns a dict of per-species results (predictions, MAE, MAPE) plus a
    combined MAE across all species/aviaries, so you can compare directly
    against the baseline's reported combined MAE of ~11.50 (MAPE ~10.6%).
    """
    from detect_species import normalize_species_name as _norm

    gt = ground_truth.copy()
    # ground_truth.csv uses `common_name` — map to normalised form
    if "common_name" in gt.columns:
        gt["species_norm"] = gt["common_name"].apply(_norm)
    elif "species" in gt.columns:
        gt["species_norm"] = gt["species"].apply(_norm)

    ft = feature_table.copy()
    if "species_norm" not in ft.columns:
        if "species" in ft.columns:
            ft["species_norm"] = ft["species"].apply(_norm)

    # Merge on aviary_id + normalised species
    aviary_col_gt = "aviary_id" if "aviary_id" in gt.columns else "aviary"
    aviary_col_ft = "aviary_id" if "aviary_id" in ft.columns else "aviary"
    merged = ft.merge(
        gt[[aviary_col_gt, "species_norm", "count"]],
        left_on=[aviary_col_ft, "species_norm"],
        right_on=[aviary_col_gt, "species_norm"],
        how="inner",
    )

    if merged.empty:
        print("[calibrate] WARNING: merge produced empty table. Check column names.")
        print(f"  feature_table cols: {list(ft.columns[:10])}")
        print(f"  ground_truth cols: {list(gt.columns)}")
        return {}

    auto_cols = get_numeric_feature_cols(merged, prefer_cols=feature_cols)
    # Make sure they are non-NaN and have variance
    usable = [c for c in auto_cols
              if c in merged.columns
              and merged[c].notna().sum() >= 2
              and merged[c].std() > 0]

    print(f"[calibrate] Using {len(usable)} feature columns: {usable[:8]}{'...' if len(usable)>8 else ''}")

    results = {}
    all_preds, all_true = [], []

    for species_norm, sub in merged.groupby("species_norm"):
        sub = sub.reset_index(drop=True)
        y = sub["count"].values.astype(float)
        n = len(sub)

        # Always compute ratio baseline on primary feature
        primary_col = next(
            (c for c in ["n_detections", "total_detections", "detection_rate_per_hour"]
             if c in sub.columns and sub[c].notna().all()),
            usable[0] if usable else None
        )
        ratio_result = None
        if primary_col:
            ratio_result = ratio_baseline(sub[primary_col].values.astype(float), y)

        # LOO regression if we have usable features and n >= 3
        loo_result = None
        if n >= 3 and usable:
            X_cols = [c for c in usable if sub[c].notna().all()]
            if X_cols:
                X = sub[X_cols].values.astype(float)
                loo_result = loo_evaluate(X, y)
            # Also try with just the top 3 features (avoids n < p issues)
            if len(X_cols) > 3:
                X3 = sub[X_cols[:3]].values.astype(float)
                loo_3feat = loo_evaluate(X3, y)
                if ratio_result and loo_3feat["mae"] < loo_result["mae"]:
                    loo_result = loo_3feat
                    X_cols = X_cols[:3]

        # Choose best predictions for combined MAE
        best = loo_result or ratio_result
        species_result = {
            "n_aviaries": n,
            "ratio_baseline": ratio_result,
            "loo_regression": loo_result,
        }

        if best:
            all_preds.extend(best["predictions"].tolist())
            all_true.extend(y.tolist())

        # Fit final model on all data and save for eval
        if save_models and usable:
            X_cols = [c for c in usable if sub[c].notna().all()]
            if X_cols and n >= 2:
                X_full = sub[X_cols].values.astype(float)
                model, scaler = fit_species_model(X_full, y)
                ratio_val = ratio_result["ratio"] if ratio_result else None
                save_model(model, scaler, species_norm, X_cols, ratio=ratio_val)
                species_result["model_feature_cols"] = X_cols

        results[species_norm] = species_result

        mae_str = f"MAE={loo_result['mae']:.1f}" if loo_result else (
            f"ratio MAE={ratio_result['mae']:.1f}" if ratio_result else "no data")
        print(f"  {species_norm} (n={n}): {mae_str}")

    if all_true:
        combined_mae = float(mean_absolute_error(all_true, all_preds))
        combined_mape = float(mean_absolute_percentage_error(all_true, all_preds) * 100)
        results["combined"] = {"mae": combined_mae, "mape": combined_mape}
        print(f"\n[calibrate] Combined MAE: {combined_mae:.2f}  MAPE: {combined_mape:.1f}%")
        print(f"            (Baseline reference: MAE ~11.50, MAPE ~10.6%)")

    return results



def predict_eval(feature_table: pd.DataFrame,
                  eval_aviary_id: str) -> List[dict]:
    """
    Use saved (fitted) models to predict population counts for an eval aviary.

    Called incrementally during eval processing -- once features for an eval
    aviary are built, this generates its predictions without re-fitting.

    Returns a list of {"aviary_id", "species", "predicted_count"} dicts.
    """
    from detect_species import normalize_species_name as _norm
    from config import TARGET_SPECIES

    predictions = []

    for species_display in TARGET_SPECIES:
        species_norm = _norm(species_display)
        bundle = load_model(species_norm)
        if bundle is None:
            print(f"[predict_eval] No model found for {species_norm} -- skipping")
            continue

        model = bundle["model"]
        scaler = bundle["scaler"]
        feature_cols = bundle["feature_cols"]
        ratio = bundle.get("ratio")

        # Subset this aviary's features for this species
        aviary_mask = (feature_table.get("aviary_id", pd.Series("")) == eval_aviary_id)
        norm_col = "species_norm" if "species_norm" in feature_table else "species"
        if norm_col not in feature_table.columns:
            continue
        species_mask = feature_table[norm_col] == species_norm
        row = feature_table[aviary_mask & species_mask]

        if row.empty:
            # Species not detected in this aviary → predict 0
            predicted = 0
        else:
            available_cols = [c for c in feature_cols if c in row.columns]
            if len(available_cols) < len(feature_cols):
                missing = set(feature_cols) - set(available_cols)
                print(f"[predict_eval] {species_norm}: missing features {missing} — using ratio fallback")
                primary = row.get("n_detections", pd.Series([0])).values[0]
                predicted = max(0, int(round(ratio * primary))) if ratio else 0
            else:
                X = row[available_cols].fillna(0).values.astype(float)
                if scaler:
                    X = scaler.transform(X)
                raw = model.predict(X)[0]
                predicted = max(0, int(round(float(raw))))

        predictions.append({
            "aviary_id": eval_aviary_id,
            "species": species_display,
            "predicted_count": predicted,
        })

    return predictions

