# src/prediction/podium_model.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.prediction.feature_builder import FEATURES, build_m1_feature_table


@dataclass
class PredictionOutput:
    probability: float
    threshold: float
    predicted_podium: bool
    feature_values: Dict[str, float]
    top_positive_shap: List[Dict[str, Any]]
    top_negative_shap: List[Dict[str, Any]]
    lime_contributions: List[Dict[str, Any]]
    global_shap_summary: List[str]
    shap_figure: Any


class SavedPodiumPredictor:
    """Loads the saved Milestone 1 artifact and runs live inference + SHAP/LIME."""

    def __init__(self, bundle_path: Path, data_dir: Path) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Saved Milestone 1 model bundle not found at '{bundle_path}'. "
                "Run `python train_and_save_m1.py` once first."
            )
        bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.preprocessor = bundle["preprocessor"]
        self.threshold: float = float(bundle["threshold"])
        self.features: List[str] = bundle["features"]
        self.feature_names_out: List[str] = bundle["feature_names_out"]
        self.global_shap_summary: List[str] = bundle["global_shap_summary"]
        self.train_medians: Dict[str, float] = bundle["train_medians"]
        self.random_seed: int = int(bundle.get("random_seed", 42))

        self.tree_explainer = shap.TreeExplainer(self.model)
        self.base_value = float(np.ravel(self.tree_explainer.expected_value)[-1])
        self.lime_explainer = LimeTabularExplainer(
            bundle["lime_background"],
            feature_names=self.feature_names_out,
            class_names=["no podium", "podium"],
            discretize_continuous=True,
            random_state=self.random_seed,
        )

        # Historical pre-race feature table for auto-filling known driver-race rows & actual outcomes
        self.history_table = build_m1_feature_table(data_dir)

    def lookup_driver_race(
        self,
        driver_id: Optional[int],
        race_name: Optional[str] = None,
        season: Optional[int] = None,
        circuit_id: Optional[int] = None,
        chat_overrides: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, Any], set[str], Dict[str, Any]]:
        """
        Pre-fill features from a chat message.
        Returns:
          - values_dict: feature -> value (historical or default median)
          - defaulted_fields: set of feature names filled with defaults (shown in gray in UI)
          - meta: race_label, race_date_iso, actual_finish, constructorId, circuitId
        """
        df = self.history_table
        # With no identifying filter at all (the blank manual form) every row
        # matches, and taking "the latest matching race" would seed the form
        # with one arbitrary driver's real result - including their actual
        # finish.  Fall through to the training-median defaults instead.
        has_filter = (
            driver_id is not None
            or season is not None
            or circuit_id is not None
            or bool(race_name)
        )
        sub = df.copy()
        if driver_id is not None:
            sub = sub[sub["driverId"] == driver_id]
        if season is not None:
            sub = sub[sub["year"] == season]
        if race_name:
            sub = sub[sub["race_name"].str.lower() == race_name.lower()]
        elif circuit_id is not None:
            sub = sub[sub["circuitId"] == circuit_id]

        defaulted: set[str] = set()
        values: Dict[str, Any] = {}
        meta: Dict[str, Any] = {
            "driver_name": "Selected Driver",
            "race_label": f"{season or ''} {race_name or ''}".strip() or "Custom Pre-Race Scenario",
            "race_date_iso": None,
            "actual_finish": None,
            "actual_status": None,
            "constructorId": None,
            "circuitId": circuit_id,
        }

        if has_filter and len(sub) > 0:
            # Take the latest matching race row
            row = sub.sort_values("date").iloc[-1]
            meta["driver_name"] = str(row["driver_full_name"])
            meta["race_label"] = f"{int(row['year'])} {row['race_name']} ({row['circuit_name']})"
            meta["race_date_iso"] = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
            meta["actual_finish"] = int(row["positionOrder"]) if pd.notna(row["positionOrder"]) else None
            meta["actual_status"] = str(row["status"])
            meta["constructorId"] = int(row["constructorId"]) if pd.notna(row["constructorId"]) else None
            meta["circuitId"] = int(row["circuitId"]) if pd.notna(row["circuitId"]) else None

            for f in FEATURES:
                v = row[f]
                if pd.isna(v):
                    values[f] = round(float(self.train_medians.get(f, 0.0)), 3)
                    defaulted.add(f)
                else:
                    values[f] = int(v) if float(v).is_integer() else round(float(v), 3)
        else:
            # Driver exists in history, but specific race wasn't matched -> seed from driver's latest known form + defaults
            if driver_id is not None:
                drv_rows = df[df["driverId"] == driver_id].sort_values("date")
                if len(drv_rows) > 0:
                    last = drv_rows.iloc[-1]
                    meta["driver_name"] = str(last["driver_full_name"])
                    for f in ["driver_form_podium_rate", "driver_form_mean_finish", "driver_form_quali_gap", "driver_career_starts", "driver_age_years"]:
                        if pd.notna(last[f]):
                            values[f] = int(last[f]) if float(last[f]).is_integer() else round(float(last[f]), 3)

            for f in FEATURES:
                if f not in values:
                    med = self.train_medians.get(f, 0.0)
                    values[f] = int(med) if float(med).is_integer() else round(float(med), 3)
                    defaulted.add(f)

        # Apply explicit pre-race hints extracted from chat (e.g., "starting P4" or "on pole")
        if chat_overrides:
            for k, v in chat_overrides.items():
                if k in FEATURES:
                    values[k] = v
                    defaulted.discard(k)
            if "grid" in chat_overrides:
                values["grid_position"] = int(chat_overrides["grid"])
                values["grid_missing"] = 0
                defaulted.discard("grid_position")
                defaulted.discard("grid_missing")
            if "quali_pos" in chat_overrides:
                values["qualifying_position"] = int(chat_overrides["quali_pos"])
                values["qualifying_missing"] = 0
                defaulted.discard("qualifying_position")
                defaulted.discard("qualifying_missing")

        return values, defaulted, meta

    def predict_and_explain(self, clean_features: Dict[str, float]) -> PredictionOutput:
        frame = pd.DataFrame([{f: clean_features.get(f, np.nan) for f in self.features}], dtype=float)
        Xt = self.preprocessor.transform(frame)
        prob = float(self.model.predict_proba(Xt)[0, 1])
        pred_podium = prob >= self.threshold

        # Live SHAP local values (Milestone 1 Section 11.2)
        raw_shap = self.tree_explainer.shap_values(Xt)
        if isinstance(raw_shap, list):
            raw_shap = raw_shap[1]
        if raw_shap.ndim == 3:
            row_shap = raw_shap[0, :, -1]
        else:
            row_shap = raw_shap[0]

        pairs = [
            {
                "feature": fname,
                "shap_contribution": round(float(val), 4),
                "raw_value": clean_features.get(fname, "imputed"),
            }
            for fname, val in zip(self.feature_names_out, row_shap)
            if not fname.endswith("_was_missing") or abs(float(val)) > 0.02
        ]
        pos_sorted = sorted([p for p in pairs if p["shap_contribution"] > 0], key=lambda x: x["shap_contribution"], reverse=True)[:4]
        neg_sorted = sorted([p for p in pairs if p["shap_contribution"] < 0], key=lambda x: x["shap_contribution"])[:4]

        # Live LIME local explanation (Milestone 1 Section 11.2)
        lime_exp = self.lime_explainer.explain_instance(
            Xt[0],
            lambda m: self.model.predict_proba(m),
            num_features=8,
        )
        lime_list = [{"rule": cond, "weight": round(float(w), 4)} for cond, w in lime_exp.as_list()]

        fig = self._plot_local_shap(row_shap, prob)

        return PredictionOutput(
            probability=prob,
            threshold=self.threshold,
            predicted_podium=pred_podium,
            feature_values={k: (None if pd.isna(v) else v) for k, v in clean_features.items()},
            top_positive_shap=pos_sorted,
            top_negative_shap=neg_sorted,
            lime_contributions=lime_list,
            global_shap_summary=self.global_shap_summary,
            shap_figure=fig,
        )

    def _plot_local_shap(self, row_shap: np.ndarray, prob: float):
        order = np.argsort(np.abs(row_shap))[::-1][:10][::-1]
        names = [self.feature_names_out[i] for i in order]
        vals = [float(row_shap[i]) for i in order]

        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=110)
        colors = ["#1f6f8b" if v >= 0 else "#e08a3c" for v in vals]
        ax.barh(names, vals, color=colors, height=0.68)
        ax.axvline(0.0, color="#222222", linewidth=0.9)
        ax.set_xlabel("SHAP contribution (log-odds shift vs baseline)")
        ax.set_title(f"Live Local SHAP Contributions (Podium Score = {prob:.3f})")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        return fig