"""
Offline automated verification suite for Milestone 3 (no Neo4j or Groq key required).

Run with pytest (when installed):
    pytest f1-graph-rag/tests/test_milestone3.py -v

Or directly with standard Python:
    python f1-graph-rag/tests/test_milestone3.py
"""
from __future__ import annotations

import math
import os
import sys
import types
from collections import Counter
from datetime import datetime
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
REPO_ROOT = PROJECT_DIR.parent
DATA_DIR = REPO_ROOT if (REPO_ROOT / "drivers.csv").exists() else PROJECT_DIR

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


# ---------------------------------------------------------------------------
# Minimal fallback shims ONLY when optional third-party packages are absent
# from the current Python interpreter (allows 100% offline execution anywhere).
# ---------------------------------------------------------------------------
def _install_optional_shims() -> None:
    try:
        import dotenv  # noqa: F401
    except ModuleNotFoundError:
        m = types.ModuleType("dotenv")
        m.load_dotenv = lambda *a, **kw: False
        sys.modules["dotenv"] = m

    try:
        import openai  # noqa: F401
    except ModuleNotFoundError:
        m = types.ModuleType("openai")

        class _DummyOpenAI:
            def __init__(self, *a, **kw):
                raise RuntimeError("OpenAI client should not be invoked when API key is empty")

        m.OpenAI = _DummyOpenAI
        sys.modules["openai"] = m

    try:
        import neo4j  # noqa: F401
    except ModuleNotFoundError:
        m = types.ModuleType("neo4j")
        m.GraphDatabase = object
        sys.modules["neo4j"] = m

    try:
        import numpy  # noqa: F401
    except ModuleNotFoundError:
        np_mod = types.ModuleType("numpy")
        np_mod.float32 = float
        np_mod.nan = float("nan")
        np_mod.isnan = math.isnan
        np_mod.isinf = math.isinf

        class _Arr(list):
            def __matmul__(self, other):
                if self and isinstance(self[0], (list, _Arr)):
                    return _Arr([sum(a * b for a, b in zip(row, other)) for row in self])
                return sum(a * b for a, b in zip(self, other))

        def _asarray(data, dtype=None):
            if isinstance(data, (list, tuple)) and data and isinstance(data[0], (list, tuple)):
                return _Arr([_Arr([float(x) for x in row]) for row in data])
            return _Arr([float(x) for x in data])

        np_mod.asarray = _asarray
        np_mod.max = lambda arr: max(arr)
        sys.modules["numpy"] = np_mod

    try:
        import pandas  # noqa: F401
    except ModuleNotFoundError:
        pd_mod = types.ModuleType("pandas")

        class _StrAccessor:
            def __init__(self, vals):
                self._vals = vals

            def lower(self):
                return _Series([str(v).lower() for v in self._vals])

        class _Series(list):
            @property
            def str(self):
                return _StrAccessor(self)

            def __eq__(self, other):
                return _Series([v == other for v in self])

            def __and__(self, other):
                return _Series([bool(a) and bool(b) for a, b in zip(self, other)])

        class _Iloc:
            def __init__(self, rows):
                self._rows = rows

            def __getitem__(self, idx):
                return self._rows[idx]

        class _Loc:
            def __init__(self, df):
                self._df = df

            def __getitem__(self, key):
                idx_val, col = key
                for row in self._df._rows:
                    if row[self._df._index_name] == idx_val:
                        return row[col]
                raise KeyError(key)

        class _GroupBy:
            def __init__(self, df, by):
                self._df = df
                self._by = by

            def agg(self, **named_aggs):
                groups: dict = {}
                for row in self._df._rows:
                    groups.setdefault(row[self._by], []).append(row)
                out_rows = []
                for gval, grows in groups.items():
                    out = {self._by: gval}
                    for out_col, (src_col, func) in named_aggs.items():
                        vals = [
                            float(r[src_col])
                            for r in grows
                            if r.get(src_col) is not None and not (isinstance(r.get(src_col), float) and math.isnan(r.get(src_col)))
                        ]
                        out[out_col] = (sum(vals) / len(vals)) if vals else float("nan")
                    out_rows.append(out)
                res = _DataFrame(out_rows)
                res._index_name = self._by
                return res

        class _DataFrame:
            def __init__(self, rows, index=None, columns=None):
                self._rows = [dict(r) for r in rows] if rows and isinstance(rows[0], dict) else list(rows)
                self.columns = list(self._rows[0].keys()) if (self._rows and isinstance(self._rows[0], dict)) else (columns or [])
                self._index_name = None
                self.loc = _Loc(self)
                self.iloc = _Iloc(self._rows)

            def __len__(self):
                return len(self._rows)

            def __getitem__(self, key):
                if isinstance(key, str):
                    return _Series([r.get(key) for r in self._rows])
                # Boolean mask filtering
                return _DataFrame([r for r, keep in zip(self._rows, key) if keep])

            def __setitem__(self, col, vals):
                for r, v in zip(self._rows, vals):
                    r[col] = v
                if col not in self.columns:
                    self.columns.append(col)

            def sort_values(self, col):
                return _DataFrame(sorted(self._rows, key=lambda r: r.get(col)))

            def groupby(self, by):
                return _GroupBy(self, by)

            def iterrows(self):
                for i, r in enumerate(self._rows):
                    yield i, r

        class _Timestamp:
            def __init__(self, val):
                self._dt = datetime.strptime(str(val)[:10], "%Y-%m-%d")

            def strftime(self, fmt):
                return self._dt.strftime(fmt)

        def _isna(val):
            return val is None or (isinstance(val, float) and math.isnan(val))

        def _to_numeric(seq, errors="raise"):
            out = []
            for x in seq:
                if x is None:
                    out.append(None)
                elif isinstance(x, bool):
                    out.append(1.0 if x else 0.0)
                else:
                    try:
                        out.append(float(x))
                    except (TypeError, ValueError):
                        if errors == "coerce":
                            out.append(None)
                        else:
                            raise
            return out

        pd_mod.DataFrame = _DataFrame
        pd_mod.Series = _Series
        pd_mod.Timestamp = _Timestamp
        pd_mod.isna = _isna
        pd_mod.notna = lambda v: not _isna(v)
        pd_mod.to_numeric = _to_numeric
        sys.modules["pandas"] = pd_mod

    for mod_name in ("joblib", "shap", "matplotlib", "matplotlib.pyplot", "lime", "lime.lime_tabular"):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ModuleNotFoundError:
                stub = types.ModuleType(mod_name)
                if mod_name == "lime.lime_tabular":
                    stub.LimeTabularExplainer = object
                sys.modules[mod_name] = stub


_install_optional_shims()

import pandas as pd

from config import load_settings
from evaluation.eval_intents import EVAL_INTENT_SET, compute_accuracy
from evaluation.eval_llms import (
    QUALITATIVE_EVAL_ITEMS,
    build_qualitative_rubric_sheet,
    check_numbers_grounded,
    has_causal_violation,
    summarize_qa_records,
)
from evaluation.heldout_intents import HELDOUT_INTENT_SET
from src.llm.llm_client import LLMClient, LLMResponse
from src.llm.prompts import (
    PREDICTION_FALLBACK_SCOPE_NOTE,
    build_grounded_qa_prompt,
    build_prediction_explainer_prompt,
    build_prediction_fallback_rows,
    feature_mentioned_in_text,
)
from src.nlu.entity_extractor import EntityExtractor
from src.nlu.intent_classifiers import (
    EmbeddingIntentClassifier,
    LLMIntentClassifier,
    RuleBasedIntentClassifier,
    build_llm_intent_system_prompt,
    is_implicit_followup,
)
from src.nlu.intents import ALL_INTENTS, INTENT_SPECS
from src.pipeline.session_manager import SessionCache
from src.prediction.feature_builder import FEATURES, validate_manual_features
from src.prediction.podium_model import SavedPodiumPredictor, compute_xai_consensus


def _valid_feature_row() -> dict[str, str]:
    return {
        "grid_position": "5",
        "grid_missing": "0",
        "qualifying_position": "5",
        "q1_gap_percent": "0.35",
        "q1_gap_observed": "1",
        "reached_q2": "1",
        "reached_q3": "1",
        "qualifying_missing": "0",
        "driver_form_podium_rate": "0.4",
        "driver_form_mean_finish": "4.2",
        "driver_form_quali_gap": "0.45",
        "driver_career_starts": "109",
        "constructor_form_podium_rate": "0.3",
        "constructor_form_mechanical_rate": "0.0",
        "driver_standing_rank": "5",
        "driver_standing_points": "58",
        "driver_standing_missing": "0",
        "constructor_standing_rank": "3",
        "constructor_standing_points": "96",
        "constructor_standing_missing": "0",
        "round": "6",
        "field_size": "20",
        "driver_age_years": "24.5",
        "is_home": "0",
    }


def _make_offline_predictor() -> SavedPodiumPredictor:
    """Create a lightweight SavedPodiumPredictor with realistic history rows for offline lookup tests."""
    pred = object.__new__(SavedPodiumPredictor)
    pred.train_medians = {
        "grid_position": 10.0,
        "grid_missing": 0.0,
        "qualifying_position": 10.0,
        "q1_gap_percent": 1.2,
        "q1_gap_observed": 1.0,
        "reached_q2": 1.0,
        "reached_q3": 0.0,
        "qualifying_missing": 0.0,
        "driver_form_podium_rate": 0.0,
        "driver_form_mean_finish": 10.0,
        "driver_form_quali_gap": 1.3,
        "driver_career_starts": 40.0,
        "constructor_form_podium_rate": 0.0,
        "constructor_form_mechanical_rate": 0.1,
        "driver_standing_rank": 10.0,
        "driver_standing_points": 12.0,
        "driver_standing_missing": 0.0,
        "constructor_standing_rank": 6.0,
        "constructor_standing_points": 25.0,
        "constructor_standing_missing": 0.0,
        "round": 8.0,
        "field_size": 20.0,
        "driver_age_years": 27.0,
        "is_home": 0.0,
    }
    norris_miami = {
        "driverId": 846,
        "driver_full_name": "Lando Norris",
        "year": 2024,
        "race_name": "Miami Grand Prix",
        "circuitId": 79,
        "circuit_name": "Miami International Autodrome",
        "constructorId": 1,
        "date": "2024-05-05",
        "positionOrder": 1,
        "status": "Finished",
        **{k: float(v) for k, v in _valid_feature_row().items()},
    }
    pred.history_table = pd.DataFrame([norris_miami])
    return pred


# ---------------------------------------------------------------------------
# 1. Prediction Validation Tests
# ---------------------------------------------------------------------------
def test_validate_manual_features_valid_row() -> None:
    cleaned, errs = validate_manual_features(_valid_feature_row())
    assert errs == []
    assert cleaned is not None
    assert len(cleaned) == len(FEATURES)
    assert cleaned["grid_position"] == 5.0


def test_validate_manual_features_missing_required() -> None:
    row = _valid_feature_row()
    row["grid_position"] = ""
    cleaned, errs = validate_manual_features(row)
    assert cleaned is None
    assert any("Starting Grid Position" in e for e in errs)


def test_validate_manual_features_non_numeric_bool_flag_no_crash() -> None:
    row = _valid_feature_row()
    row["grid_missing"] = "abc"
    cleaned, errs = validate_manual_features(row)
    assert cleaned is None
    assert any("Invalid numeric format" in e for e in errs)


def test_validate_manual_features_strict_bool_values() -> None:
    for bad in ("0.5", "-1", "2"):
        row = _valid_feature_row()
        row["is_home"] = bad
        cleaned, errs = validate_manual_features(row)
        assert cleaned is None, f"Expected rejection for bool={bad}"
        assert errs


def test_validate_manual_features_cross_field_checks() -> None:
    # grid_position > field_size
    row = _valid_feature_row()
    row["grid_position"] = "22"
    row["field_size"] = "20"
    cleaned, errs = validate_manual_features(row)
    assert cleaned is None
    assert any("cannot exceed 'Race Field Size'" in e for e in errs)

    # qualifying_position > field_size
    row2 = _valid_feature_row()
    row2["qualifying_position"] = "21"
    row2["field_size"] = "20"
    cleaned2, errs2 = validate_manual_features(row2)
    assert cleaned2 is None
    assert any("Qualifying Classification" in e and "Race Field Size" in e for e in errs2)

    # reached_q3 == 1 when reached_q2 == 0
    row3 = _valid_feature_row()
    row3["reached_q2"] = "0"
    row3["reached_q3"] = "1"
    cleaned3, errs3 = validate_manual_features(row3)
    assert cleaned3 is None
    assert any("Reached Q3" in e and "Reached Q2" in e for e in errs3)

    # qualifying_missing == 1 with reached_q3 == 1
    row4 = _valid_feature_row()
    row4["qualifying_missing"] = "1"
    row4["reached_q3"] = "1"
    cleaned4, errs4 = validate_manual_features(row4)
    assert cleaned4 is None
    assert any("Qualifying Data Missing" in e for e in errs4)


# ---------------------------------------------------------------------------
# 2. lookup_driver_race Modes & Pre-Fill Tests
# ---------------------------------------------------------------------------
def test_lookup_driver_race_blank_manual_form() -> None:
    pred = _make_offline_predictor()
    vals, defaulted, meta = pred.lookup_driver_race(driver_id=None)
    assert meta["actual_finish"] is None
    assert meta["driverId"] is None
    assert meta["mode"] == "blank_manual"
    assert meta["driver_name"] == "Selected Driver"
    assert defaulted == set(FEATURES)
    assert all(meta["supplied_source"][f] == "defaulted" for f in FEATURES)
    assert len(vals) == len(FEATURES)


def test_lookup_driver_race_partial_chat_hypothetical() -> None:
    pred = _make_offline_predictor()
    vals, defaulted, meta = pred.lookup_driver_race(
        driver_id=846,
        chat_overrides={"grid": 4},
    )
    assert meta["actual_finish"] is None
    assert meta["race_date_iso"] is None
    assert meta["mode"] == "hypothetical_chat"
    assert meta["driverId"] == 846
    assert meta["driver_name"] == "Lando Norris"
    assert vals["grid_position"] == 4
    assert "grid_position" not in defaulted
    assert meta["supplied_source"]["grid_position"] == "from_chat"
    assert len(defaulted) >= len(FEATURES) - 2


def test_lookup_driver_race_full_historical() -> None:
    pred = _make_offline_predictor()
    vals, defaulted, meta = pred.lookup_driver_race(
        driver_id=846,
        race_name="Miami Grand Prix",
        season=2024,
    )
    assert meta["mode"] == "historical_race"
    assert meta["driverId"] == 846
    assert meta["actual_finish"] == 1
    assert meta["race_date_iso"] == "2024-05-05"
    assert vals["grid_position"] == 5
    assert defaulted == set()
    assert meta["supplied_source"]["grid_position"] == "from_race_csv"


# ---------------------------------------------------------------------------
# 3. NLU, EntityExtractor & SessionCache Tests
# ---------------------------------------------------------------------------
def test_intents_expanded_and_embedding_top_k_no_sim_only_ood() -> None:
    assert len(ALL_INTENTS) == 10
    for intent, spec in INTENT_SPECS.items():
        assert len(spec.example_phrasings) == 10, f"{intent} should have 10 seed phrasings"

    class _MockEncoder:
        def encode(self, texts, normalize_embeddings=True):
            out = []
            for t in texts:
                tl = t.lower()
                if any(k in tl for k in ("salary", "weather", "fifa", "tyre", "python", "net worth", "rain", "safety car", "nba", "pasta", "ambiguous-no-ood")):
                    out.append([0.99, 0.01])
                else:
                    out.append([0.01, 0.99])
            return out

    emb_clf = EmbeddingIntentClassifier(top_k=2, encoder=_MockEncoder())
    assert emb_clf.top_k == 2
    # High similarity to out_of_scope WITHOUT explicit OOD trigger must return needs_rephrase, NEVER out_of_scope
    res = emb_clf.classify("ambiguous-no-ood phrasing")
    assert res.intent != "out_of_scope" and res.needs_rephrase is True
    # Explicit OOD trigger -> out_of_scope
    res_ood = emb_clf.classify("What is Max Verstappen's annual salary?")
    assert res_ood.intent == "out_of_scope"


def test_entity_extractor_and_session_cache() -> None:
    ext = EntityExtractor(DATA_DIR)
    clf = RuleBasedIntentClassifier()

    # Red Bull Ring -> circuit only, never constructor Red Bull
    r_rbr = ext.extract("Tell me the altitude and country of the Red Bull Ring.")
    assert r_rbr.entities["circuit"]["circuit_name"] == "Red Bull Ring"
    assert "constructor" not in r_rbr.entities

    # Decade range parsing
    r_dec = ext.extract("How reliable was Lotus in the 1970s?")
    assert r_dec.entities.get("start_year") == 1970 and r_dec.entities.get("end_year") == 1979

    # Ambiguous surname + season preserved
    r_sch = ext.extract("How many wins did Schumacher have in 2004?")
    assert "driver" in r_sch.ambiguities and r_sch.entities.get("season") == 2004

    # Implicit follow-up guard
    assert is_implicit_followup("Who is Messi?", "driver_performance") is False
    assert is_implicit_followup("And in 2020?", "driver_performance") is True

    # SessionCache standalone isolation, follow-up, OOD preservation & clarification
    cache = SessionCache()
    q1 = "How many wins did Lewis Hamilton have at Silverstone before 2020?"
    e1 = ext.extract(q1)
    i1 = clf.classify(q1, cached_intent=cache.last_intent, extracted_entities=e1.entities)
    act1 = cache.update_from_turn(i1.intent, e1, i1.is_followup, user_text=q1)
    assert act1["circuit"]["circuit_name"] == "Silverstone Circuit"

    # Follow-up keeps driver & circuit, replaces season
    q2 = "And in 2020?"
    e2 = ext.extract(q2)
    i2 = clf.classify(q2, cached_intent=cache.last_intent, extracted_entities=e2.entities)
    act2 = cache.update_from_turn(i2.intent, e2, i2.is_followup, user_text=q2)
    assert act2["season"] == 2020 and act2["circuit"]["circuit_name"] == "Silverstone Circuit"

    # OOD preserves cache
    act_ood = cache.update_from_turn("out_of_scope", ext.extract("What is Max Verstappen's salary?"), False)
    assert act_ood == act2

    # Standalone turn clears stale circuit
    q4 = "How many points did Alonso score in 2023?"
    e4 = ext.extract(q4)
    i4 = clf.classify(q4, cached_intent=cache.last_intent, extracted_entities=e4.entities)
    act4 = cache.update_from_turn(i4.intent, e4, i4.is_followup, user_text=q4)
    assert act4["driver"]["full_name"] == "Fernando Alonso" and "circuit" not in act4

    # Schumacher clarification preserves season=2004
    cache.set_pending_ambiguity("driver", r_sch.ambiguities["driver"], "driver_performance", "How many wins did Schumacher have in 2004?", r_sch)
    resolved = cache.try_resolve_clarification("Michael")
    assert resolved is not None and resolved["entities"]["season"] == 2004
    assert resolved["entities"]["driver"]["full_name"] == "Michael Schumacher"


# ---------------------------------------------------------------------------
# 4. LLMClient Fallback & Evaluation / Qualitative Sheet Tests
# ---------------------------------------------------------------------------
def test_llm_client_fallback_chat_and_prediction() -> None:
    settings = load_settings()
    mcfg = settings.models["qwen/qwen3.8-27b"]
    old_val = os.environ.pop(mcfg.api_key_env, None)
    try:
        # Chat fallback
        chat_rows = [{"driver": "Charles Leclerc", "podiums": 11, "wins": 3}]
        chat_msgs = build_grounded_qa_prompt(
            "How many podiums did Leclerc get in 2022?",
            "driver_performance",
            {"season": 2022},
            chat_rows,
            "Grand Prix race results only.",
            few_shot=False,
        )
        chat_resp = LLMClient().generate(mcfg, chat_msgs, fallback_rows=chat_rows, scope_note="Grand Prix race results only.")
        assert chat_resp.error_banner == "API connection error"
        assert chat_resp.used_fallback is True
        assert "Charles Leclerc" in chat_resp.answer and "11" in chat_resp.answer

        # Prediction fallback
        pos = [{"feature": "grid_position", "shap_contribution": 0.42, "raw_value": 1}]
        neg = [{"feature": "constructor_form_mechanical_rate", "shap_contribution": -0.15, "raw_value": 0.2}]
        pred_rows = build_prediction_fallback_rows(
            "Max Verstappen", "2023 Bahrain Grand Prix", 0.953, 0.809, True, pos, neg
        )
        pred_msgs = build_prediction_explainer_prompt(
            "Max Verstappen", "2023 Bahrain Grand Prix", 0.953, 0.809, True,
            {"grid_position": 1}, pos, neg, ["grid_position"], {},
        )
        pred_resp = LLMClient().generate(
            mcfg, pred_msgs, fallback_rows=pred_rows, scope_note=PREDICTION_FALLBACK_SCOPE_NOTE, max_tokens=420
        )
        assert pred_resp.error_banner == "API connection error"
        assert "The knowledge graph has no data" not in pred_resp.answer
        assert "95.3%" in pred_resp.answer and "80.9%" in pred_resp.answer and "PODIUM (Top 3)" in pred_resp.answer
    finally:
        if old_val is not None:
            os.environ[mcfg.api_key_env] = old_val


def test_qualitative_sheet_and_eval_intents_consistency() -> None:
    assert len(QUALITATIVE_EVAL_ITEMS) == 40
    counts = Counter(intent for intent, _ in QUALITATIVE_EVAL_ITEMS)
    assert set(counts.keys()) == set(ALL_INTENTS) and all(v == 4 for v in counts.values())

    settings = load_settings()
    df = build_qualitative_rubric_sheet(settings, dry_run=True)
    assert len(df) == 40
    for col in ("Item#", "Intent", "Question", "Rater1_Fluency(1-5)", "Rater2_Fluency(1-5)", "Causal_Language_Flag(Y/N)"):
        assert col in df.columns

    # Grounding & fidelity sanity checks
    rows = [{"driver": "Lewis Hamilton", "circuit": "Silverstone Circuit", "wins": 6, "starts": 13}]
    assert check_numbers_grounded("Before 2020, Lewis Hamilton won 6 times in 13 starts at Silverstone.", rows, "How many wins did Hamilton have at Silverstone before 2020?") == (True, True)
    assert feature_mentioned_in_text("driver_form_podium_rate", "His strong recent podium rate pushed the estimate up.")
    assert has_causal_violation("Starting on pole guarantees a podium.") is True

    # Rule-based intent evaluation matches report.tex (50/50 tuning, 14/30 held-out)
    rule_clf = RuleBasedIntentClassifier()
    acc_50 = compute_accuracy([lbl for _, lbl in EVAL_INTENT_SET], [rule_clf.classify(q).intent for q, _ in EVAL_INTENT_SET])
    acc_30 = compute_accuracy([lbl for _, lbl in HELDOUT_INTENT_SET], [rule_clf.classify(q).intent for q, _ in HELDOUT_INTENT_SET])
    assert acc_50 == 1.0, f"Expected 100% tuning accuracy, got {acc_50:.2%}"
    assert round(acc_30, 4) == round(14 / 30, 4), f"Expected 14/30 (46.67%) held-out accuracy, got {acc_30:.2%}"

    # OOD / latency aggregation excludes skipped OOD from latency means
    summary = summarize_qa_records([
        {"model": "m1", "correct": True, "faithful": True, "ood_refused": True, "latency_ms": None, "in_tok": None, "out_tok": None},
        {"model": "m1", "correct": False, "faithful": False, "ood_refused": False, "latency_ms": None, "in_tok": None, "out_tok": None},
        {"model": "m1", "correct": True, "faithful": True, "ood_refused": None, "latency_ms": 800.0, "in_tok": 400, "out_tok": 50},
    ])
    assert summary.loc["m1", "ood_refusal"] == 0.5
    assert summary.loc["m1", "mean_latency_ms"] == 800.0


def test_xai_consensus_agreement() -> None:
    top_pos = [
        {"feature": "grid_position", "shap_contribution": 1.4, "raw_value": 1},
        {"feature": "driver_form_podium_rate", "shap_contribution": 0.7, "raw_value": 0.8},
    ]
    top_neg = [
        {"feature": "constructor_form_mechanical_rate", "shap_contribution": -0.5, "raw_value": 0.2},
    ]
    lime_list = [
        {"rule": "grid_position <= -0.80", "weight": 0.42},
        {"rule": "0.10 < driver_form_podium_rate <= 0.90", "weight": 0.25},
        {"rule": "qualifying_position <= -0.50", "weight": 0.19},
    ]
    cons = compute_xai_consensus(top_pos, top_neg, lime_list, k=3)
    assert cons["k"] == 3
    assert cons["agree_count"] == 2
    assert set(cons["shared_features"]) == {"grid_position", "driver_form_podium_rate"}


def test_llm_intent_classifier_strict_rephrase_and_followup() -> None:
    sys_prompt = build_llm_intent_system_prompt()
    for intent in ALL_INTENTS:
        assert intent in sys_prompt
        assert INTENT_SPECS[intent].description in sys_prompt
    assert "unsure" in sys_prompt

    class _StubLLM:
        def __init__(self, responses):
            self._responses = list(responses)
            self.calls = 0

        def generate(self, model_cfg, messages, **kwargs):
            self.calls += 1
            return self._responses.pop(0)

    stub = _StubLLM([
        LLMResponse("qwen/qwen3.8-27b", "  `driver_performance` \n", None, 210.0, 400, 3, False),
        LLMResponse("qwen/qwen3.8-27b", "unsure", None, 180.0, 400, 2, False),
        LLMResponse("qwen/qwen3.8-27b", "not_a_real_intent", None, 190.0, 400, 4, False),
        LLMResponse("qwen/qwen3.8-27b", "Direct reading...", "API connection error", 0.0, 0, 0, True),
    ])
    clf = LLMIntentClassifier(llm_client=stub)

    # 1. Implicit follow-up must reuse cached_intent WITHOUT calling the LLM
    r_fu = clf.classify("And in 2020?", cached_intent="driver_performance")
    assert r_fu.intent == "driver_performance" and r_fu.is_followup is True and r_fu.needs_rephrase is False
    assert stub.calls == 0

    # 2. Exact valid label (with backticks/whitespace stripped) succeeds
    r_ok = clf.classify("How many wins did Hamilton have at Silverstone?")
    assert r_ok.intent == "driver_performance" and r_ok.needs_rephrase is False and r_ok.latency_ms == 210.0

    # 3. 'unsure' -> needs_rephrase=True
    r_unsure = clf.classify("Tell me something about F1")
    assert r_unsure.needs_rephrase is True and r_unsure.intent == "uncertain"

    # 4. Invalid / hallucinated label -> needs_rephrase=True
    r_bad = clf.classify("Random text")
    assert r_bad.needs_rephrase is True and r_bad.intent == "uncertain"

    # 5. API error / fallback -> needs_rephrase=True
    r_err = clf.classify("How many poles did Senna take?")
    assert r_err.needs_rephrase is True and r_err.intent == "uncertain"
    assert stub.calls == 4


if __name__ == "__main__":
    test_fns = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in test_fns:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nALL {len(test_fns)} MILESTONE 3 TESTS PASSED.")
