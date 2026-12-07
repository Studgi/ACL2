# train_and_save_m1.py
"""
Run ONCE before launching the Streamlit app to serialize the exact Milestone 1
model, preprocessing pipeline, validation threshold, feature metadata, and
SHAP/LIME explainer background into artifacts/m1_podium_bundle.joblib.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import shap
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import load_settings
from src.prediction.feature_builder import (
    FEATURE_GROUPS,
    FEATURES,
    TRAIN_END,
    VALIDATION_END,
    build_m1_feature_table,
)

RANDOM_SEED = 42

# Milestone 3 section 4.b: "using the threshold you selected in Milestone 1".
# Milestone 1 selected 0.809 on the validation split - class_weight="balanced"
# inflates the predicted probabilities, so 0.5 is not the operating point.
# The F1-optimal cut is recomputed below purely as a cross-check and is NOT
# what the application uses.
MILESTONE1_THRESHOLD = 0.809


def best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, cuts = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision * recall / np.where(precision + recall == 0, 1, precision + recall)
    return float(cuts[np.argmax(f1[:-1])])


def main() -> None:
    settings = load_settings()
    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building Milestone 1 leakage-safe feature table from CSVs...")
    table = build_m1_feature_table(settings.data_dir)

    train_df = table[table["year"] <= TRAIN_END].copy()
    val_df = table[(table["year"] > TRAIN_END) & (table["year"] <= VALIDATION_END)].copy()

    X_train = train_df[FEATURES].astype(float)
    y_train = train_df["podium"].to_numpy(dtype=int)
    X_val = val_df[FEATURES].astype(float)
    y_val = val_df["podium"].to_numpy(dtype=int)

    # Exact Section 8 preprocessing pipeline (fit on train only)
    preprocessor = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    Xt_train = preprocessor.fit_transform(X_train)
    Xt_val = preprocessor.transform(X_val)

    indicator_names = [
        f"{FEATURES[i]}_was_missing"
        for i in preprocessor.named_steps["impute"].indicator_.features_
    ]
    feature_names_out = FEATURES + indicator_names

    # Exact Section 9 winning HistGradientBoostingClassifier hyperparameters
    gb_params = dict(
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=5.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    model = HistGradientBoostingClassifier(**gb_params).fit(Xt_train, y_train)

    p_val = model.predict_proba(Xt_val)[:, 1]
    recomputed = best_threshold(y_val, p_val)
    threshold = MILESTONE1_THRESHOLD

    # Global SHAP summary from Milestone 1 Section 11.1
    explainer = shap.TreeExplainer(model)
    sample_idx = np.random.RandomState(RANDOM_SEED).choice(len(Xt_val), size=min(600, len(Xt_val)), replace=False)
    shap_vals = explainer.shap_values(Xt_val[sample_idx])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, -1]

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top_global_idx = np.argsort(mean_abs_shap)[::-1][:8]
    global_shap_summary = [
        f"{feature_names_out[i]} (mean |SHAP| = {mean_abs_shap[i]:.3f})"
        for i in top_global_idx
    ]

    # Data-justified valid ranges & medians for Manual Form validation (Section 4.a.2)
    medians = X_train.median(numeric_only=True).to_dict()

    # Subsample of Xt_train for live LIME initialization (Section 11.2)
    lime_bg_idx = np.random.RandomState(RANDOM_SEED).choice(len(Xt_train), size=min(2000, len(Xt_train)), replace=False)

    bundle = {
        "model_name": "HistGradientBoostingClassifier (Milestone 1)",
        "model": model,
        "preprocessor": preprocessor,
        "threshold": threshold,
        "features": FEATURES,
        "feature_groups": FEATURE_GROUPS,
        "feature_names_out": feature_names_out,
        "global_shap_summary": global_shap_summary,
        "train_medians": medians,
        "lime_background": Xt_train[lime_bg_idx],
        "random_seed": RANDOM_SEED,
    }

    bundle_path = out_dir / "m1_podium_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    # Cache precomputed history lookup table for fast app startup
    history_joblib_path = out_dir / "m1_history_lookup.joblib"
    joblib.dump(table, history_joblib_path, compress=3)
    try:
        table.to_parquet(out_dir / "m1_history_lookup.parquet", index=False)
    except Exception:
        pass

    print(f"Saved Milestone 1 bundle -> {bundle_path.resolve()}")
    print(f"Saved precomputed lookup cache -> {history_joblib_path.resolve()}")
    print(f"  Features: {len(FEATURES)} raw -> {len(feature_names_out)} after missing indicators")
    print(f"  Threshold in use (Milestone 1): {threshold:.4f}")
    print(f"  F1-optimal cut on this rebuild (cross-check only): {recomputed:.4f}")
    print(f"  Top global SHAP features: {global_shap_summary[:4]}")


if __name__ == "__main__":
    main()