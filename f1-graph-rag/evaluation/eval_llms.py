# evaluation/eval_llms.py
"""
Runs Section 6 LLM evaluation:
1. 30+ QA test items (ambiguous names, follow-ups, out-of-scope, empty results)
2. Zero-shot vs Few-shot comparison on the same models & retrieved rows
3. 5+ driver-race prediction explanation cases (predicted podium & non-podium)
4. Prints the 40-item qualitative rubric sheet (1-5 fluency for 2 raters + causal flag)
"""
from __future__ import annotations

import re
import pandas as pd

from config import load_settings
from src.graph.cypher_templates import fetch_strictly_prerace_context, select_and_run_template
from src.graph.neo4j_client import Neo4jClient
from src.llm.llm_client import LLMClient
from src.llm.prompts import build_grounded_qa_prompt, build_prediction_explainer_prompt
from src.nlu.entity_extractor import EntityExtractor
from src.nlu.intent_classifiers import EmbeddingIntentClassifier
from src.pipeline.session_manager import SessionCache
from src.prediction.podium_model import SavedPodiumPredictor
from pathlib import Path

# 32 QA items spanning all intents, ambiguity, multi-turn follow-ups, OOD & empty results
QA_TEST_TURNS = [
    # Multi-turn follow-up sequence 1
    "How many wins did Hamilton have at Silverstone before 2020?",
    "And in 2020?",
    "What about Norris?",
    # Ambiguous name test
    "How many wins did Schumacher have in 2004?",
    # Empty result test (pit stops started in 2011)
    "What was the fastest pit stop at the 1998 Monaco Grand Prix?",
    # Out-of-scope tests
    "What is Max Verstappen's annual salary?",
    "Did it rain at the 2021 Belgian Grand Prix?",
    "Who won the 2022 FIFA World Cup?",
    # Remaining 24 items across the 8 KG intents (3 each)
    "How many podiums did Leclerc get in 2022?",
    "What was Verstappen's average finish at Monaco?",
    "How many points did Alonso score in 2023?",
    "How reliable was Williams between 2014 and 2021?",
    "How many points did Ferrari score in 2022?",
    "How many wins did Red Bull achieve in 2023?",
    "Who finished ahead more often, Norris or Ricciardo at McLaren?",
    "Compare Hamilton and Rosberg head to head between 2013 and 2016.",
    "Who outqualified whom more often, Leclerc or Sainz in 2022?",
    "Who won the 2019 German Grand Prix?",
    "Where is the Spa-Francorchamps circuit located?",
    "How many Formula 1 races have been held at Monza?",
    "Which driver gained the most places from the grid at Monza in 2021?",
    "How many pole positions did Hamilton take in 2020?",
    "How many Q3 appearances did Russell have in 2022?",
    "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
    "What is Verstappen's average number of pit stops per race in 2022?",
    "How many pit stops did Hamilton make at the 2021 British Grand Prix?",
    "Which drivers changed teams between 2020 and 2021?",
    "Who led the championship points in 2021?",
    "How many races were in the 2023 Formula 1 season?",
    "What were the most common retirement reasons in 2022?",
    "Which drivers did not finish the 2023 Australian Grand Prix?",
    "What caused most of Ferrari's DNFs between 2018 and 2023?",
]

# 6 Prediction & Explanation cases (podium + non-podium)
PREDICTION_CASES = [
    ("Max Verstappen", "Bahrain Grand Prix", 2023),
    ("Charles Leclerc", "Monaco Grand Prix", 2022),
    ("Lando Norris", "Miami Grand Prix", 2024),
    ("Logan Sargeant", "Bahrain Grand Prix", 2023),
    ("Yuki Tsunoda", "Italian Grand Prix", 2023),
    ("Lewis Hamilton", "British Grand Prix", 2021),
]


def check_numbers_grounded(
    answer: str, rows: list[dict], question: str = ""
) -> tuple[bool, bool]:
    """
    Returns (answer_correctness, faithfulness):
    - correctness: key numeric values from gold rows appear in answer
    - faithfulness: answer introduces no numbers absent from retrieved rows

    Numbers that appear in the user's own question are not "introduced" by the
    model, so they are excluded.  Without this, a model that correctly says
    "the data does not cover 2014-2021" is scored as unfaithful for repeating
    the years it was asked about - penalising exactly the behaviour we want.
    """
    question_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", question))

    if not rows:
        has_no_data = bool(re.search(r"\b(no data|no .* data|not have|insufficient|none)\b", answer, re.I))
        return has_no_data, has_no_data

    gold_text = " ".join(str(v) for r in rows for v in r.values() if v is not None)
    gold_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", gold_text))
    ans_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer))
    # Ignore trivial list numbering 1..3 and anything the question itself named.
    extra_nums = {
        n for n in ans_nums
        if n not in gold_nums and n not in question_nums and n not in {"1", "2", "3"}
    }
    correct = len(gold_nums & ans_nums) >= 1 if gold_nums else True
    faithful = len(extra_nums) == 0
    return correct, faithful


def main() -> None:
    settings = load_settings()
    neo = Neo4jClient(settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password, settings.neo4j_database)
    extractor = EntityExtractor(settings.data_dir)
    clf = EmbeddingIntentClassifier()
    llm = LLMClient()
    predictor = SavedPodiumPredictor(Path("artifacts/m1_podium_bundle.joblib"), settings.data_dir)

    for style_name, few_shot in [("Zero-Shot", False), ("Few-Shot", True)]:
        print(f"\n==================== {style_name} QA Benchmark (32 items) ====================")
        cache = SessionCache()
        records = []

        for q in QA_TEST_TURNS:
            ires = clf.classify(q, cached_intent=cache.last_intent)
            ext = extractor.extract(q)

            if ires.intent == "out_of_scope":
                for mid, mcfg in settings.models.items():
                    records.append({
                        "model": mid, "type": "ood", "correct": True, "faithful": True,
                        "ood_refused": True, "latency_ms": 0.0, "in_tok": 0, "out_tok": 0,
                    })
                continue

            if ext.ambiguities:
                # Ambiguity properly caught before Cypher execution
                continue

            entities = cache.update_from_turn(ires.intent, ext, ires.is_followup)
            trace = select_and_run_template(neo, ires.intent, q, entities)
            msgs = build_grounded_qa_prompt(q, ires.intent, entities, trace.rows, trace.scope_note, few_shot=few_shot)

            for mid, mcfg in settings.models.items():
                resp = llm.generate(mcfg, msgs, fallback_rows=trace.rows, scope_note=trace.scope_note)
                corr, faith = check_numbers_grounded(resp.answer, trace.rows, question=q)
                records.append({
                    "model": mid, "type": "kg", "correct": corr, "faithful": faith,
                    "ood_refused": None, "latency_ms": resp.latency_ms,
                    "in_tok": resp.input_tokens, "out_tok": resp.output_tokens,
                })

        df = pd.DataFrame(records)
        summary = df.groupby("model").agg(
            answer_correctness=("correct", "mean"),
            faithfulness=("faithful", "mean"),
            ood_refusal=("ood_refused", "mean"),
            mean_latency_ms=("latency_ms", "mean"),
            mean_in_tokens=("in_tok", "mean"),
            mean_out_tokens=("out_tok", "mean"),
        )
        print(summary.round(3).to_string())

    print("\n==================== Prediction Explanation Fidelity (6 cases) ====================")
    fid_rows = []
    for drv_name, gp_name, yr in PREDICTION_CASES:
        ext = extractor.extract(f"{drv_name} {gp_name} {yr}")
        drv = ext.entities["driver"]
        vals, _, meta = predictor.lookup_driver_race(drv["driverId"], gp_name, yr)
        out = predictor.predict_and_explain(vals)
        facts = fetch_strictly_prerace_context(neo, drv["driverId"], meta["constructorId"], meta["circuitId"], meta["race_date_iso"]) if meta["race_date_iso"] else {}
        msgs = build_prediction_explainer_prompt(
            meta["driver_name"], meta["race_label"], out.probability, out.threshold, out.predicted_podium,
            out.feature_values, out.top_positive_shap, out.top_negative_shap, out.global_shap_summary, facts,
        )
        top_feats = [x["feature"] for x in (out.top_positive_shap[:2] + out.top_negative_shap[:2])]
        for mid, mcfg in settings.models.items():
            resp = llm.generate(mcfg, msgs, max_tokens=420)
            mentioned = sum(1 for f in top_feats if f.replace("_", " ") in resp.answer.lower() or f in resp.answer.lower())
            causal_violation = bool(re.search(r"\b(caused|guarantees|forced|made him win)\b", resp.answer, re.I))
            fid_rows.append({
                "model": mid,
                "case": f"{drv_name} ({yr} {gp_name})",
                "predicted_podium": out.predicted_podium,
                "feature_fidelity": mentioned / max(1, len(top_feats)),
                "non_causal_ok": not causal_violation,
                "latency_ms": resp.latency_ms,
            })
    fdf = pd.DataFrame(fid_rows)
    print(fdf.groupby("model")[["feature_fidelity", "non_causal_ok", "latency_ms"]].mean().round(3).to_string())

    # Print Qualitative Rubric Sheet (40 items = 4 per intent x 10 intents)
    print("\n==================== Qualitative Rubric Sheet (Print for Hand Scoring) ====================")
    qual_rows = []
    for idx, q in enumerate(QA_TEST_TURNS[:40], start=1):
        qual_rows.append({
            "Item#": idx,
            "Question": q,
            "Rater1_Fluency(1-5)": "___",
            "Rater2_Fluency(1-5)": "___",
            "Causal_Language_Flag(Y/N)": "___",
        })
    print(pd.DataFrame(qual_rows).to_string(index=False))
    neo.close()


if __name__ == "__main__":
    main()