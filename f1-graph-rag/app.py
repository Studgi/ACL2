# app.py
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from config import load_settings
from src.graph.cypher_templates import fetch_strictly_prerace_context, select_and_run_template
from src.graph.neo4j_client import Neo4jClient
from src.llm.llm_client import LLMClient
from src.llm.prompts import build_grounded_qa_prompt, build_prediction_explainer_prompt
from src.nlu.entity_extractor import EntityExtractor
from src.nlu.intent_classifiers import EmbeddingIntentClassifier, RuleBasedIntentClassifier
from src.pipeline.logger import log_turn
from src.pipeline.session_manager import SessionCache
from src.pipeline.subgraph_view import render_retrieval_trace
from src.prediction.feature_builder import FEATURE_GROUPS, FEATURE_SPECS, FEATURES, validate_manual_features
from src.prediction.podium_model import SavedPodiumPredictor

st.set_page_config(page_title="F1 Graph-RAG & Podium Explainer", page_icon="🏎️", layout="wide")


@st.cache_resource
def init_services():
    settings = load_settings()
    neo = Neo4jClient(
        uri=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    )
    extractor = EntityExtractor(settings.data_dir)
    neural_clf = EmbeddingIntentClassifier()
    rule_clf = RuleBasedIntentClassifier()
    llm = LLMClient()
    predictor = SavedPodiumPredictor(Path("artifacts/m1_podium_bundle.joblib"), settings.data_dir)
    return settings, neo, extractor, neural_clf, rule_clf, llm, predictor


settings, neo, extractor, neural_clf, rule_clf, llm, predictor = init_services()

# Initialize session state
if "active_view" not in st.session_state:
    st.session_state.active_view = "Chat Assistant"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "session_cache" not in st.session_state:
    st.session_state.session_cache = SessionCache()
if "pred_form_values" not in st.session_state:
    vals, defaulted, meta = predictor.lookup_driver_race(driver_id=None)
    st.session_state.pred_form_values = vals
    st.session_state.pred_defaulted = defaulted
    st.session_state.pred_meta = meta
if "pred_output" not in st.session_state:
    st.session_state.pred_output = None
if "pred_llm_text" not in st.session_state:
    st.session_state.pred_llm_text = None
if "pred_llm_error" not in st.session_state:
    st.session_state.pred_llm_error = None

cache: SessionCache = st.session_state.session_cache

# ---------------------------------------------------------------------------
# Sidebar: Navigation, Model Comparison Selectors & Live Entity Cache
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🏎️ F1 Graph-RAG System")
    view_choice = st.radio(
        "Active View",
        ["Chat Assistant", "Podium Prediction"],
        index=0 if st.session_state.active_view == "Chat Assistant" else 1,
    )
    st.session_state.active_view = view_choice

    st.markdown("---")
    st.subheader("LLM Comparison Settings")
    model_ids = list(settings.models.keys())
    model_a_id = st.selectbox("Model A (Left Column)", model_ids, index=0)
    model_b_id = st.selectbox("Model B (Right Column)", model_ids, index=min(1, len(model_ids) - 1))
    prompt_style = st.radio("QA Prompt Style", ["Few-Shot", "Zero-Shot"], horizontal=True)
    classifier_choice = st.radio("Intent Classifier", ["Neural Embeddings", "Rule-Based"], horizontal=True)

    st.markdown("---")
    st.subheader("Session Entity Cache")
    st.caption("Persists across follow-ups; out-of-scope turns do not clear it.")
    cache_view = cache.display_dict()
    st.table(pd.DataFrame(list(cache_view.items()), columns=["Slot", "Cached Value"]))
    if st.button("Reset Session & Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.session_cache = SessionCache()
        st.rerun()


# ---------------------------------------------------------------------------
# Helper: Execute In-Domain KG Turn & Compare Two Models Side-by-Side
# ---------------------------------------------------------------------------
def run_kg_turn(user_msg: str, intent: str, active_entities: dict) -> dict:
    trace = select_and_run_template(neo, intent, user_msg, active_entities)
    few_shot = prompt_style == "Few-Shot"
    messages = build_grounded_qa_prompt(
        question=user_msg,
        intent=intent,
        entities=active_entities,
        rows=trace.rows,
        scope_note=trace.scope_note,
        few_shot=few_shot,
    )

    resp_a = llm.generate(settings.models[model_a_id], messages, fallback_rows=trace.rows, scope_note=trace.scope_note)
    resp_b = llm.generate(settings.models[model_b_id], messages, fallback_rows=trace.rows, scope_note=trace.scope_note)

    for resp in (resp_a, resp_b):
        log_turn(
            settings.log_path,
            {
                "view": "chat",
                "user_message": user_msg,
                "intent": intent,
                "entities": active_entities,
                "template": trace.template_name,
                "cypher": trace.cypher,
                "params": trace.params,
                "retrieved_rows": trace.rows,
                "prompt": messages,
                "answer": resp.answer,
                "model": resp.model_id,
                "error_banner": resp.error_banner,
                "latency_ms": resp.latency_ms,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
            },
        )

    return {
        "role": "assistant",
        "type": "in_domain",
        "intent": intent,
        "entities": active_entities,
        "trace": trace,
        "resp_a": resp_a,
        "resp_b": resp_b,
    }


# ===========================================================================
# VIEW 1: GROUNDED GRAPH-RAG CHAT VIEW
# ===========================================================================
if st.session_state.active_view == "Chat Assistant":
    st.header("Formula 1 Knowledge Graph Assistant")
    st.caption("Grounded strictly in the Milestone 2 Neo4j Knowledge Graph (1950–2024). Ask multi-hop questions, follow up with 'And in 2020?', or ask for a podium prediction.")

    # Render full conversation history in the same thread
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            elif msg["type"] == "clarification":
                st.warning(msg["content"])
            elif msg["type"] == "out_of_scope":
                # Section 5.4: Out-of-domain refusal with NO retrieval trace
                st.info(msg["content"])
            elif msg["type"] == "in_domain":
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"**Model: `{msg['resp_a'].model_id}`**")
                    if msg["resp_a"].error_banner:
                        st.error(msg["resp_a"].error_banner)
                    st.write(msg["resp_a"].answer)
                with col_b:
                    st.markdown(f"**Model: `{msg['resp_b'].model_id}`**")
                    if msg["resp_b"].error_banner:
                        st.error(msg["resp_b"].error_banner)
                    st.write(msg["resp_b"].answer)

                render_retrieval_trace(msg["trace"], msg["intent"], msg["entities"])

    user_input = st.chat_input("Ask about F1 drivers, teams, circuits, pit stops, or 'Predict Norris at the 2024 Miami Grand Prix'...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        # Step A: Check if user is answering an earlier ambiguity clarification
        resolved = cache.try_resolve_clarification(user_input)
        if resolved:
            turn_record = run_kg_turn(resolved["question"], resolved["intent"], resolved["entities"])
            st.session_state.chat_history.append(turn_record)
            st.rerun()

        # Step B: Intent Classification + Entity Extraction
        clf = neural_clf if classifier_choice == "Neural Embeddings" else rule_clf
        intent_res = clf.classify(user_input, cached_intent=cache.last_intent)
        extraction = extractor.extract(user_input)

        # Step C: Handle uncertain intent (ask user to rephrase rather than guessing)
        if intent_res.needs_rephrase:
            clarify_msg = (
                "I'm not completely sure which type of Formula 1 question you're asking. "
                "Could you rephrase it (for example, asking about driver stats, constructor reliability, "
                "head-to-head results, qualifying, pit stops, or a podium prediction)?"
            )
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": clarify_msg})
            st.rerun()

        # Step D: Out-of-scope refusal (cache preserved, NO retrieval trace)
        if intent_res.intent == "out_of_scope":
            refusal = "I do not have the knowledge in the Formula 1 Knowledge Graph to answer that question."
            log_turn(
                settings.log_path,
                {
                    "view": "chat",
                    "user_message": user_input,
                    "intent": "out_of_scope",
                    "entities": cache.entities,
                    "template": None,
                    "cypher": None,
                    "params": None,
                    "retrieved_rows": [],
                    "prompt": None,
                    "answer": refusal,
                    "model": "none",
                    "latency_ms": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                },
            )
            st.session_state.chat_history.append({"role": "assistant", "type": "out_of_scope", "content": refusal})
            st.rerun()

        # Step E: Ambiguous surname / circuit -> ask user instead of guessing
        if extraction.ambiguities:
            slot, cands = next(iter(extraction.ambiguities.items()))
            names = ", ".join(c.get("full_name") or c.get("circuit_name", "") for c in cands[:8])
            cache.pending_clarification = {
                "type": "ambiguity",
                "slot": slot,
                "candidates": cands,
                "intent": intent_res.intent,
                "original_question": user_input,
            }
            clarify_msg = f"Multiple matches found for **{slot}**: {names}. Which specific one did you mean?"
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": clarify_msg})
            st.rerun()

        # Step F: Merge entities with session cache
        active_entities = cache.update_from_turn(intent_res.intent, extraction, intent_res.is_followup)

        # Step G: Check missing required entities
        missing_prompt = cache.check_missing_entities(intent_res.intent, active_entities)
        if missing_prompt:
            st.session_state.chat_history.append({"role": "assistant", "type": "clarification", "content": missing_prompt})
            st.rerun()

        # Step H: Route podium_prediction intent -> pre-fill Prediction View and switch!
        if intent_res.intent == "podium_prediction":
            drv = active_entities.get("driver", {})
            circ = active_entities.get("circuit", {})
            vals, defaulted, meta = predictor.lookup_driver_race(
                driver_id=drv.get("driverId"),
                race_name=active_entities.get("race_name"),
                season=active_entities.get("season"),
                circuit_id=circ.get("circuitId"),
                chat_overrides=extraction.pre_race_overrides,
            )
            st.session_state.pred_form_values = vals
            st.session_state.pred_defaulted = defaulted
            st.session_state.pred_meta = meta
            st.session_state.pred_output = None
            st.session_state.pred_llm_text = None
            st.session_state.active_view = "Podium Prediction"
            st.rerun()

        # Step I: Execute parameterised Cypher + generate side-by-side LLM answers
        turn_record = run_kg_turn(user_input, intent_res.intent, active_entities)
        st.session_state.chat_history.append(turn_record)
        st.rerun()


# ===========================================================================
# VIEW 2: PODIUM PREDICTION & EXPLAINER VIEW
# ===========================================================================
else:
    st.header("Podium Prediction & Live SHAP/LIME Explainer")
    meta = st.session_state.pred_meta
    defaulted_fields: set[str] = st.session_state.pred_defaulted
    current_vals: dict = st.session_state.pred_form_values

    st.info(
        f"**Target Entry:** {meta.get('driver_name', 'Driver')} — **{meta.get('race_label', 'Custom Pre-Race Input')}**. "
        "Fields highlighted in **gray** were not supplied in chat and are filled with default values; edit any field below and press **Predict**."
    )

    # Gray visual styling for defaulted inputs (Section 4.a.1)
    st.markdown(
        """
        <style>
        .defaulted-badge {
            display: inline-block;
            background-color: #e5e7eb;
            color: #4b5563;
            font-size: 0.72rem;
            padding: 1px 6px;
            border-radius: 4px;
            margin-bottom: 2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.form("podium_prediction_form"):
        raw_form_inputs: dict[str, str] = {}
        for group_name, group_cols in FEATURE_GROUPS.items():
            st.subheader(f"{group_name.capitalize()} Features")
            cols = st.columns(3)
            for idx, fname in enumerate(group_cols):
                spec = FEATURE_SPECS[fname]
                with cols[idx % 3]:
                    is_def = fname in defaulted_fields
                    if is_def:
                        st.markdown(f"<span class='defaulted-badge'>Defaulted (gray) · {spec.unit}</span>", unsafe_allow_html=True)
                    else:
                        st.caption(f"Supplied / Resolved · {spec.unit}")

                    init_val = current_vals.get(fname, "")
                    raw_form_inputs[fname] = st.text_input(
                        label=f"{spec.label} [{spec.min_val:g}..{spec.max_val:g}]",
                        value="" if init_val is None else str(init_val),
                        help=spec.help_text,
                        key=f"inp_{fname}",
                    )

        submitted = st.form_submit_button("Predict Podium & Explain", type="primary", use_container_width=True)

    if submitted:
        cleaned_features, validation_errors = validate_manual_features(raw_form_inputs)
        if validation_errors:
            # Section 4.a.2: Refuse missing/out-of-range inputs clearly and return NO probability
            st.session_state.pred_output = None
            st.session_state.pred_llm_text = None
            st.error("**Input Validation Failed — No probability returned:**\n\n" + "\n".join(f"- {e}" for e in validation_errors))
        else:
            assert cleaned_features is not None
            st.session_state.pred_form_values = cleaned_features
            st.session_state.pred_defaulted = set()

            pred_out = predictor.predict_and_explain(cleaned_features)
            st.session_state.pred_output = pred_out

            # Retrieve strictly pre-race KG facts (r.date < race_date_iso)
            prerace_facts = {}
            drv_cached = cache.entities.get("driver", {})
            if drv_cached.get("driverId") and meta.get("race_date_iso"):
                prerace_facts = fetch_strictly_prerace_context(
                    neo,
                    driver_id=drv_cached["driverId"],
                    constructor_id=meta.get("constructorId"),
                    circuit_id=meta.get("circuitId"),
                    race_date_iso=meta["race_date_iso"],
                )

            exp_messages = build_prediction_explainer_prompt(
                driver_name=meta.get("driver_name", "Driver"),
                race_label=meta.get("race_label", "Race"),
                probability=pred_out.probability,
                threshold=pred_out.threshold,
                predicted_podium=pred_out.predicted_podium,
                feature_values=pred_out.feature_values,
                top_positive_shap=pred_out.top_positive_shap,
                top_negative_shap=pred_out.top_negative_shap,
                global_shap_summary=pred_out.global_shap_summary,
                prerace_kg_facts=prerace_facts,
            )
            llm_exp = llm.generate(settings.models[model_a_id], exp_messages, max_tokens=420)
            st.session_state.pred_llm_text = llm_exp.answer
            st.session_state.pred_llm_error = llm_exp.error_banner

            log_turn(
                settings.log_path,
                {
                    "view": "prediction",
                    "driver": meta.get("driver_name"),
                    "race": meta.get("race_label"),
                    "features": pred_out.feature_values,
                    "probability": pred_out.probability,
                    "threshold": pred_out.threshold,
                    "predicted_podium": pred_out.predicted_podium,
                    "top_positive_shap": pred_out.top_positive_shap,
                    "top_negative_shap": pred_out.top_negative_shap,
                    "prompt": exp_messages,
                    "answer": llm_exp.answer,
                    "model": llm_exp.model_id,
                    "latency_ms": llm_exp.latency_ms,
                    "input_tokens": llm_exp.input_tokens,
                    "output_tokens": llm_exp.output_tokens,
                },
            )

    # Display Prediction Metrics + Local Explanation Plot beside LLM Explanation
    if st.session_state.pred_output is not None:
        out = st.session_state.pred_output
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric("Podium Probability Score", f"{out.probability:.1%}", f"Threshold: {out.threshold:.1%}")
        m2.metric("Predicted Class", "🏆 PODIUM (Top 3)" if out.predicted_podium else "Outside Top 3")
        actual_pos = meta.get("actual_finish")
        m3.metric(
            "Actual Finish (Historical)",
            f"P{actual_pos} ({meta.get('actual_status')})" if actual_pos is not None else "Unknown / Future",
        )

        left_plot, right_text = st.columns([1.15, 1])
        with left_plot:
            st.subheader("Live Local Explanation (SHAP & LIME)")
            st.pyplot(out.shap_figure)
            with st.expander("View Live LIME Weights Table"):
                st.dataframe(pd.DataFrame(out.lime_contributions), use_container_width=True, hide_index=True)
        with right_text:
            st.subheader("Plain-Language F1 Fan Explanation")
            if st.session_state.pred_llm_error:
                st.error(st.session_state.pred_llm_error)
            st.write(st.session_state.pred_llm_text)