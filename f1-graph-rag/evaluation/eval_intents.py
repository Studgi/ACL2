# evaluation/eval_intents.py
"""
Evaluates Rule-Based vs Neural Embedding intent classifiers on BOTH:
  1. EVAL_INTENT_SET (50 labelled questions: 5 per intent across all 10 intents)
  2. HELDOUT_INTENT_SET (30 strictly held-out questions: 3 per intent across all 10 intents)

Prints accuracy and full confusion matrices for both classifiers on both sets (Section 6).
"""
from __future__ import annotations

import argparse
import os
import time
from typing import List, Optional, Sequence, Tuple

from config import load_settings
from evaluation.heldout_intents import HELDOUT_INTENT_SET
from src.nlu.intent_classifiers import (
    EmbeddingIntentClassifier,
    LLMIntentClassifier,
    RuleBasedIntentClassifier,
)
from src.nlu.intents import ALL_INTENTS

# 50 labelled tuning-set evaluation questions (5 per intent across all 10 intents)
EVAL_INTENT_SET: List[Tuple[str, str]] = [
    # 1. driver_performance (5)
    ("How many Grand Prix victories did Vettel achieve in 2013?", "driver_performance"),
    ("What is Raikkonen's mean finishing spot at Spa?", "driver_performance"),
    ("Total career points accumulated by Button?", "driver_performance"),
    ("How many times did Bottas stand on the rostrum in 2020?", "driver_performance"),
    ("Give me Sainz's race summary for 2023.", "driver_performance"),
    # 2. constructor_performance (5)
    ("What was Red Bull's finish rate between 2010 and 2013?", "constructor_performance"),
    ("Total championship points earned by Mercedes in 2016?", "constructor_performance"),
    ("How many races has McLaren won at Silverstone?", "constructor_performance"),
    ("How dependable was Renault from 2005 to 2009?", "constructor_performance"),
    ("Show Aston Martin's podium tally in 2023.", "constructor_performance"),
    # 3. head_to_head (5)
    ("Between Vettel and Webber at Red Bull, who beat the other more?", "head_to_head"),
    ("Prost vs Senna in shared Grand Prix starts.", "head_to_head"),
    ("Did Russell outscore Hamilton in 2022?", "head_to_head"),
    ("Who was quicker in qualifying, Gasly or Tsunoda?", "head_to_head"),
    ("Compare Massa and Alonso as Ferrari teammates.", "head_to_head"),
    # 4. race_circuit_facts (5)
    ("Which driver took victory at the 2020 Italian Grand Prix?", "race_circuit_facts"),
    ("In what city and country is Suzuka situated?", "race_circuit_facts"),
    ("How many championship events has Interlagos hosted?", "race_circuit_facts"),
    ("List the top three finishers of the 2018 British Grand Prix.", "race_circuit_facts"),
    ("Who clocked the fastest lap of the 2023 Austrian Grand Prix?", "race_circuit_facts"),
    # 5. qualifying_grid (5)
    ("Who climbed the most positions from their starting slot at Spa in 2022?", "qualifying_grid"),
    ("How many times did Senna start from P1?", "qualifying_grid"),
    ("Count Piastri's Q3 appearances during 2023.", "qualifying_grid"),
    ("Who topped qualifying for the 2021 French Grand Prix?", "qualifying_grid"),
    ("Average Saturday qualifying rank for Perez in 2023?", "qualifying_grid"),
    # 6. pit_stops_strategy (5)
    ("Which driver recorded the shortest pit lane stop at the 2022 Dutch Grand Prix?", "pit_stops_strategy"),
    ("On average, how many pit stops per race did Hamilton make in 2019?", "pit_stops_strategy"),
    ("Show all pit stops for Verstappen at the 2021 Hungarian Grand Prix.", "pit_stops_strategy"),
    ("Fastest pit stop ever recorded at Monza?", "pit_stops_strategy"),
    ("How long was Leclerc's pit stop in the 2023 Bahrain Grand Prix?", "pit_stops_strategy"),
    # 7. season_history (5)
    ("Which drivers switched constructors between 2022 and 2023?", "season_history"),
    ("Who finished first in points during the 2012 campaign?", "season_history"),
    ("List the drivers who drove for Williams in 2017.", "season_history"),
    ("How many Grand Prix rounds took place in 2019?", "season_history"),
    ("Top standings contenders in the 2007 season?", "season_history"),
    # 8. retirements_reliability (5)
    ("What were the top DNF causes across the 2021 season?", "retirements_reliability"),
    ("How many times did Alonso retire due to gearbox or engine issues?", "retirements_reliability"),
    ("Who retired from the 2022 British Grand Prix and why?", "retirements_reliability"),
    ("Breakdown of Red Bull mechanical failures between 2014 and 2018.", "retirements_reliability"),
    ("List Ricciardo's retirements in 2018.", "retirements_reliability"),
    # 9. podium_prediction (5)
    ("Predict Piastri at the 2024 Australian Grand Prix.", "podium_prediction"),
    ("What is Sainz's podium probability if he qualifies P2 at Monza?", "podium_prediction"),
    ("Will Alonso reach the podium at Monaco 2023?", "podium_prediction"),
    ("Forecast podium chances for Hamilton starting 5th.", "podium_prediction"),
    ("Run the podium model for Leclerc at Silverstone.", "podium_prediction"),
    # 10. out_of_scope (5)
    ("How much money does Max Verstappen earn per year?", "out_of_scope"),
    ("Did it rain during the 2023 Dutch Grand Prix?", "out_of_scope"),
    ("Who won the NBA finals in 2023?", "out_of_scope"),
    ("Which Pirelli tyre compound lasted longest in Jeddah?", "out_of_scope"),
    ("Explain how to invert a binary tree in C++.", "out_of_scope"),
]


def compute_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def compute_confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> List[List[int]]:
    idx = {lbl: i for i, lbl in enumerate(labels)}
    mat = [[0 for _ in labels] for _ in labels]
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            mat[idx[t]][idx[p]] += 1
    return mat


def format_confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> str:
    mat = compute_confusion_matrix(y_true, y_pred, labels)
    try:
        import pandas as pd

        return pd.DataFrame(mat, index=list(labels), columns=list(labels)).to_string()
    except ModuleNotFoundError:
        short = [lbl[:10] for lbl in labels]
        row_w = max(len(lbl) for lbl in labels) + 2
        col_w = max(max(len(s) for s in short), 4) + 1
        header = " " * row_w + "".join(s.rjust(col_w) for s in short)
        lines = [header]
        for lbl, row in zip(labels, mat):
            lines.append(lbl.ljust(row_w) + "".join(str(v).rjust(col_w) for v in row))
        return "\n".join(lines)


def evaluate_dataset(
    name: str,
    dataset: Sequence[Tuple[str, str]],
    rule_clf: RuleBasedIntentClassifier,
    neural_clf: Optional[EmbeddingIntentClassifier],
    llm_clf: Optional[LLMIntentClassifier] = None,
    llm_delay: float = 2.1,
) -> None:
    y_true = [label for _, label in dataset]
    y_rule = [rule_clf.classify(q).intent for q, _ in dataset]
    rule_acc = compute_accuracy(y_true, y_rule)

    print(f"\n==================== {name} ({len(dataset)} items) ====================")
    print(f"Rule-Based Accuracy      : {rule_acc:.2%} ({sum(t == p for t, p in zip(y_true, y_rule))}/{len(y_true)})")

    if neural_clf is not None:
        y_neural = []
        for q, _ in dataset:
            res = neural_clf.classify(q)
            y_neural.append("uncertain" if res.needs_rephrase else res.intent)
        neural_acc = compute_accuracy(y_true, y_neural)
        print(
            f"Neural Embedding Accuracy: {neural_acc:.2%} "
            f"({sum(t == p for t, p in zip(y_true, y_neural))}/{len(y_true)})"
        )
    else:
        y_neural = None
        print("Neural Embedding Accuracy: [skipped — install sentence-transformers & numpy to run]")

    y_llm: Optional[List[str]] = None
    llm_latencies: List[float] = []
    if llm_clf is not None:
        y_llm = []
        for idx, (q, _) in enumerate(dataset):
            res = llm_clf.classify(q)
            y_llm.append("uncertain" if res.needs_rephrase else res.intent)
            if res.latency_ms > 0:
                llm_latencies.append(res.latency_ms)
            if llm_delay > 0 and idx < len(dataset) - 1:
                time.sleep(llm_delay)
        llm_acc = compute_accuracy(y_true, y_llm)
        mean_lat = sum(llm_latencies) / len(llm_latencies) if llm_latencies else 0.0
        n_unc = sum(1 for p in y_llm if p == "uncertain")
        print(
            f"LLM Intent Accuracy      : {llm_acc:.2%} "
            f"({sum(t == p for t, p in zip(y_true, y_llm))}/{len(y_true)}) "
            f"| Mean Latency: {mean_lat:.1f} ms | Uncertain/Rephrase: {n_unc}"
        )

    print(f"\n=== Rule-Based Confusion Matrix ({name}) ===")
    print(format_confusion_matrix(y_true, y_rule, ALL_INTENTS))

    labels_with_unc = ALL_INTENTS + ["uncertain"]
    if y_neural is not None:
        print(f"\n=== Neural Embedding Confusion Matrix ({name}) ===")
        print(format_confusion_matrix(y_true, y_neural, labels_with_unc))

    if y_llm is not None:
        print(f"\n=== LLM Intent Confusion Matrix ({name}) ===")
        print(format_confusion_matrix(y_true, y_llm, labels_with_unc))


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Rule-Based, Neural, and LLM intent classifiers.")
    parser.add_argument(
        "--rule-only",
        action="store_true",
        help="Evaluate only the Rule-Based classifier without loading sentence-transformers.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-Transformers model name for EmbeddingIntentClassifier.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of top cosine similarities averaged per intent (default: 2).",
    )
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Compare all-MiniLM-L6-v2 vs all-mpnet-base-v2 (and top_k=1 vs top_k=2).",
    )
    parser.add_argument(
        "--include-llm",
        action="store_true",
        help="Also evaluate LLMIntentClassifier live against Groq (requires GROQ_API_KEY).",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="qwen/qwen3.8-27b",
        help="Groq model ID for LLMIntentClassifier (default: qwen/qwen3.8-27b).",
    )
    parser.add_argument(
        "--llm-delay",
        type=float,
        default=2.1,
        help="Delay in seconds between LLM classification calls to stay under Groq 30 RPM cap (default: 2.1).",
    )
    args = parser.parse_args(argv)

    rule_clf = RuleBasedIntentClassifier()
    neural_clf: Optional[EmbeddingIntentClassifier] = None
    if not args.rule_only:
        try:
            neural_clf = EmbeddingIntentClassifier(model_name=args.model, top_k=args.top_k)
        except ModuleNotFoundError as exc:
            print(f"[Notice] Skipping Neural Embedding classifier ({exc}).")

    llm_clf: Optional[LLMIntentClassifier] = None
    if args.include_llm:
        settings = load_settings()
        if os.getenv("GROQ_API_KEY", "").strip():
            model_cfg = settings.models.get(args.llm_model)
            llm_clf = LLMIntentClassifier(model_cfg=model_cfg, model_id=args.llm_model)
            print(f"[LLM] Evaluating LLMIntentClassifier ({llm_clf.model_cfg.model_id}, delay={args.llm_delay}s)...")
        else:
            print("[Notice] Skipping LLMIntentClassifier — GROQ_API_KEY is not configured.")

    evaluate_dataset(
        "Tuning Set (EVAL_INTENT_SET)",
        EVAL_INTENT_SET,
        rule_clf,
        neural_clf,
        llm_clf=llm_clf,
        llm_delay=args.llm_delay,
    )
    if llm_clf is not None and args.llm_delay > 0:
        time.sleep(args.llm_delay)
    evaluate_dataset(
        "Strictly Held-Out Set (HELDOUT_INTENT_SET)",
        HELDOUT_INTENT_SET,
        rule_clf,
        neural_clf,
        llm_clf=llm_clf,
        llm_delay=args.llm_delay,
    )

    if args.compare_models and not args.rule_only:
        print("\n==================== Embedding Model & top_k Comparison ====================")
        for mname in ("sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2"):
            for k in (1, 2):
                try:
                    cand = EmbeddingIntentClassifier(model_name=mname, top_k=k)
                except Exception as exc:
                    print(f"  {mname} (top_k={k}): unavailable ({exc})")
                    continue
                for label, ds in (("Tuning50", EVAL_INTENT_SET), ("Heldout30", HELDOUT_INTENT_SET)):
                    y_t = [lbl for _, lbl in ds]
                    y_p = [("uncertain" if cand.classify(q).needs_rephrase else cand.classify(q).intent) for q, _ in ds]
                    print(f"  {mname} | top_k={k} | {label}: {compute_accuracy(y_t, y_p):.2%}")


if __name__ == "__main__":
    main()
