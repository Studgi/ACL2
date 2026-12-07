# src/prediction/podium_model.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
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
    lime_figure: Any = None
    xai_consensus: Dict[str, Any] = field(default_factory=dict)


def _extract_base_feature_from_lime_rule(rule: str, known_features: List[str]) -> str:
    """Normalize a LIME condition string (e.g. '-0.50 < grid_position <= 0.12') to its base feature name."""
    # Check longest known feature names first so `grid_position_was_missing` or `grid_position` matches accurately
    for fname in sorted(known_features, key=len, reverse=True):
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(fname)}(?![A-Za-z0-9_])", rule):
            return fname[: -len("_was_missing")] if fname.endswith("_was_missing") else fname
    # Fallback: extract first identifier token
    m = re.search(r"[A-Za-z][A-Za-z0-9_]+", rule)
    if m:
        tok = m.group(0)
        return tok[: -len("_was_missing")] if tok.endswith("_was_missing") else tok
    return rule.strip()


def compute_xai_consensus(
    top_positive_shap: List[Dict[str, Any]],
    top_negative_shap: List[Dict[str, Any]],
    lime_contributions: List[Dict[str, Any]],
    known_features: Optional[List[str]] = None,
    k: int = 3,
) -> Dict[str, Any]:
    """Compare top-k local SHAP features against top-k local LIME features."""
    feat_vocab = list(known_features) if known_features else list(FEATURES)

    all_shap = sorted(
        list(top_positive_shap) + list(top_negative_shap),
        key=lambda x: abs(float(x.get("shap_contribution", 0.0))),
        reverse=True,
    )
    shap_top: List[str] = []
    for item in all_shap:
        fname = str(item.get("feature", ""))
        base = fname[: -len("_was_missing")] if fname.endswith("_was_missing") else fname
        if base and base not in shap_top:
            shap_top.append(base)
        if len(shap_top) >= k:
            break

    all_lime = sorted(
        list(lime_contributions),
        key=lambda x: abs(float(x.get("weight", 0.0))),
        reverse=True,
    )
    lime_top: List[str] = []
    for item in all_lime:
        base = _extract_base_feature_from_lime_rule(str(item.get("rule", "")), feat_vocab)
        if base and base not in lime_top:
            lime_top.append(base)
        if len(lime_top) >= k:
            break

    overlap = [f for f in shap_top if f in lime_top]
    denom = max(1, min(k, len(shap_top), len(lime_top)))
    return {
        "k": denom,
        "agree_count": len(overlap),
        "shared_features": overlap,
        "shap_top": shap_top,
        "lime_top": lime_top,
    }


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

        # Fast startup: load cached precomputed history table if present beside bundle
        cache_parquet = bundle_path.parent / "m1_history_lookup.parquet"
        cache_joblib = bundle_path.parent / "m1_history_lookup.joblib"
        if cache_parquet.exists():
            try:
                self.history_table = pd.read_parquet(cache_parquet)
            except Exception:
                self.history_table = joblib.load(cache_joblib) if cache_joblib.exists() else build_m1_feature_table(data_dir)
        elif cache_joblib.exists():
            self.history_table = joblib.load(cache_joblib)
        else:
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
        Pre-fill features from a chat message or preset.
        Distinguishes two clear modes:
          1. Specific historical race (driver_id AND (race_name or circuit_id) AND season):
             loads that exact historical driver-race pre-race row and actual_finish,
             marking imputed/missing values in `defaulted`.
          2. Partial / hypothetical chat prompt or blank manual form:
             NEVER attaches an arbitrary historical race's actual_finish; populates
             explicit chat hints as supplied and marks all unsupplied fields in `defaulted`.

        Returns:
          - values_dict: feature -> value (historical or default median)
          - defaulted_fields: set of feature names filled with defaults (shown in gray in UI)
          - meta: driverId, driver_name, race_label, race_date_iso, actual_finish,
                  actual_status, constructorId, circuitId, mode, supplied_source
        """
        df = self.history_table
        is_specific_historical = (
            driver_id is not None
            and season is not None
            and (bool(race_name) or circuit_id is not None)
        )

        defaulted: set[str] = set()
        values: Dict[str, Any] = {}
        supplied_source: Dict[str, str] = {}
        meta: Dict[str, Any] = {
            "driverId": driver_id,
            "driver_name": "Selected Driver",
            "race_label": f"{season or ''} {race_name or ''}".strip() or "Custom Pre-Race Scenario",
            "race_date_iso": None,
            "actual_finish": None,
            "actual_status": None,
            "constructorId": None,
            "circuitId": circuit_id,
            "mode": "blank_manual",
            "supplied_source": supplied_source,
        }

        def _fmt_num(val: float) -> Any:
            fval = float(val)
            return int(fval) if fval.is_integer() else round(fval, 3)

        matched_historical = False
        if is_specific_historical:
            sub = df[(df["driverId"] == driver_id) & (df["year"] == season)]
            if race_name:
                sub = sub[sub["race_name"].str.lower() == race_name.lower()]
            elif circuit_id is not None:
                sub = sub[sub["circuitId"] == circuit_id]

            if len(sub) > 0:
                matched_historical = True
                row = sub.sort_values("date").iloc[-1]
                meta["mode"] = "historical_race"
                meta["driverId"] = int(row["driverId"]) if pd.notna(row["driverId"]) else driver_id
                meta["driver_name"] = str(row["driver_full_name"])
                meta["race_label"] = f"{int(row['year'])} {row['race_name']} ({row['circuit_name']})"
                meta["race_date_iso"] = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
                meta["actual_finish"] = int(row["positionOrder"]) if pd.notna(row["positionOrder"]) else None
                meta["actual_status"] = str(row["status"])
                meta["constructorId"] = int(row["constructorId"]) if pd.notna(row["constructorId"]) else None
                meta["circuitId"] = int(row["circuitId"]) if pd.notna(row["circuitId"]) else None

                quali_missing_flag = bool(pd.notna(row["qualifying_missing"]) and float(row["qualifying_missing"]) == 1.0)
                for f in FEATURES:
                    v = row[f]
                    if pd.isna(v):
                        if quali_missing_flag and f in {"reached_q2", "reached_q3", "q1_gap_observed"}:
                            values[f] = 0
                        else:
                            values[f] = _fmt_num(self.train_medians.get(f, 0.0))
                        defaulted.add(f)
                        supplied_source[f] = "defaulted"
                    else:
                        values[f] = _fmt_num(v)
                        supplied_source[f] = "from_race_csv"

        if not matched_historical:
            meta["mode"] = "hypothetical_chat" if (driver_id is not None or chat_overrides) else "blank_manual"
            # Seed driver name & latest known form if driver_id is known, but NEVER attach
            # an arbitrary historical race's actual_finish and mark all unsupplied fields defaulted.
            if driver_id is not None:
                drv_rows = df[df["driverId"] == driver_id].sort_values("date")
                if len(drv_rows) > 0:
                    last = drv_rows.iloc[-1]
                    meta["driverId"] = int(last["driverId"])
                    meta["driver_name"] = str(last["driver_full_name"])
                    for f in [
                        "driver_form_podium_rate",
                        "driver_form_mean_finish",
                        "driver_form_quali_gap",
                        "driver_career_starts",
                        "driver_age_years",
                    ]:
                        if pd.notna(last[f]):
                            values[f] = _fmt_num(last[f])
                            defaulted.add(f)
                            supplied_source[f] = "defaulted"

            for f in FEATURES:
                if f not in values:
                    values[f] = _fmt_num(self.train_medians.get(f, 0.0))
                    defaulted.add(f)
                    supplied_source[f] = "defaulted"

        # Apply explicit pre-race hints extracted from chat (e.g., "starting P4" or "on pole")
        if chat_overrides:
            for k, v in chat_overrides.items():
                if k in FEATURES:
                    values[k] = v
                    defaulted.discard(k)
                    supplied_source[k] = "from_chat"
            if "grid" in chat_overrides:
                values["grid_position"] = int(chat_overrides["grid"])
                values["grid_missing"] = 0
                defaulted.discard("grid_position")
                defaulted.discard("grid_missing")
                supplied_source["grid_position"] = "from_chat"
                supplied_source["grid_missing"] = "from_chat"
            if "quali_pos" in chat_overrides:
                values["qualifying_position"] = int(chat_overrides["quali_pos"])
                values["qualifying_missing"] = 0
                defaulted.discard("qualifying_position")
                defaulted.discard("qualifying_missing")
                supplied_source["qualifying_position"] = "from_chat"
                supplied_source["qualifying_missing"] = "from_chat"

        meta["supplied_source"] = supplied_source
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
        lime_fig = self._plot_local_lime(lime_list, prob)
        consensus = compute_xai_consensus(
            pos_sorted,
            neg_sorted,
            lime_list,
            known_features=self.feature_names_out,
            k=3,
        )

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
            lime_figure=lime_fig,
            xai_consensus=consensus,
        )

    def _plot_local_lime(self, lime_list: List[Dict[str, Any]], prob: float):
        items = list(reversed(lime_list))
        labels = [str(item["rule"])[:42] for item in items]
        weights = [float(item["weight"]) for item in items]

        fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=120)
        fig.patch.set_facecolor("#F7F7F5")
        ax.set_facecolor("#F7F7F5")
        colors = ["#5E7291" if w >= 0 else "#B04A3A" for w in weights]
        ax.barh(labels, weights, color=colors, edgecolor="none", height=0.62)
        ax.axvline(0.0, color="#181818", linewidth=1.0)
        ax.set_xlabel("LIME LOCAL LINEAR WEIGHT", fontsize=8.0, fontfamily="monospace", color="#5C5C5C")
        ax.set_title(
            f"LOCAL LIME CONTRIBUTIONS · P(PODIUM) = {prob:.3f}",
            fontsize=8.8,
            fontfamily="monospace",
            color="#181818",
            loc="left",
            pad=10,
        )
        ax.tick_params(axis="both", labelsize=7.8, colors="#181818", length=3, width=0.8)
        for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            tick.set_fontfamily("monospace")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#181818")
        ax.spines["left"].set_linewidth(1.0)
        ax.spines["bottom"].set_color("#181818")
        ax.spines["bottom"].set_linewidth(1.0)
        ax.grid(axis="x", color="#D6D6D0", linestyle="-", linewidth=0.8)
        ax.set_axisbelow(True)
        plt.tight_layout()
        return fig

    def _plot_local_shap(self, row_shap: np.ndarray, prob: float):
        order = np.argsort(np.abs(row_shap))[::-1][:10][::-1]
        names = [self.feature_names_out[i] for i in order]
        vals = [float(row_shap[i]) for i in order]

        fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=120)
        fig.patch.set_facecolor("#F7F7F5")
        ax.set_facecolor("#F7F7F5")
        colors = ["#5E7291" if v >= 0 else "#B04A3A" for v in vals]
        ax.barh(names, vals, color=colors, edgecolor="none", height=0.62)
        ax.axvline(0.0, color="#181818", linewidth=1.0)
        ax.set_xlabel("SHAP CONTRIBUTION (LOG-ODDS SHIFT)", fontsize=8.0, fontfamily="monospace", color="#5C5C5C")
        ax.set_title(
            f"LOCAL SHAP CONTRIBUTIONS · P(PODIUM) = {prob:.3f}",
            fontsize=8.8,
            fontfamily="monospace",
            color="#181818",
            loc="left",
            pad=10,
        )
        ax.tick_params(axis="both", labelsize=7.8, colors="#181818", length=3, width=0.8)
        for tick in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            tick.set_fontfamily("monospace")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#181818")
        ax.spines["left"].set_linewidth(1.0)
        ax.spines["bottom"].set_color("#181818")
        ax.spines["bottom"].set_linewidth(1.0)
        ax.grid(axis="x", color="#D6D6D0", linestyle="-", linewidth=0.8)
        ax.set_axisbelow(True)
        plt.tight_layout()
        return fig