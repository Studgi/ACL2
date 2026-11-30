# src/llm/prompts.py
from __future__ import annotations

import json
from typing import Any, Dict, List

QA_PERSONA = (
    "You are an expert Formula 1 Race Data Analyst and Archivist. "
    "You communicate like a knowledgeable, concise motorsport broadcaster who relies "
    "exclusively on verified database records and never speculates."
)

FEW_SHOT_EXAMPLES = """
### Worked Examples
Example 1
Context:
- Question: How many podiums did Leclerc get in 2022?
- Intent: driver_performance
- Scope: Grand Prix race results only (sprint points are not in Result nodes).
- Retrieved Results: [{"driver": "Charles Leclerc", "starts": 22, "wins": 3, "podiums": 11, "total_points": 291.0, "from_year": 2022, "to_year": 2022}]
Answer:
Charles Leclerc scored 11 podiums (including 3 wins) across 22 Grand Prix starts in 2022, totaling 291.0 Grand Prix points. Note that these figures cover Grand Prix race results only and exclude sprint points.

Example 2
Context:
- Question: What was the fastest pit stop at the 1995 Monaco Grand Prix?
- Intent: pit_stops_strategy
- Scope: Pit stop timing records (2011-2024).
- Retrieved Results: []
Answer:
The knowledge graph has no pit stop data for the 1995 Monaco Grand Prix. Pit stop timing records in this dataset only cover seasons from 2011 to 2024.
""".strip()


def build_grounded_qa_prompt(
    question: str,
    intent: str,
    entities: Dict[str, Any],
    rows: List[Dict[str, Any]],
    scope_note: str,
    few_shot: bool = False,
) -> List[Dict[str, str]]:
    """Build the 3-part Persona / Context / Task chat message payload."""
    context_block = (
        f"### Context\n"
        f"- User Question: {question}\n"
        f"- Detected Intent: {intent}\n"
        f"- Extracted Entities: {json.dumps(entities, default=str)}\n"
        f"- Scope of Figures: {scope_note}\n"
        f"- Retrieved Results (JSON): {json.dumps(rows, default=str)}"
    )

    task_block = (
        "### Task\n"
        "1. Answer the user's question using ONLY the Retrieved Results above.\n"
        "2. Quote every number, name, and rank EXACTLY as it appears in the results.\n"
        "3. Do NOT add any count, driver, constructor, race, or fact from your own memory.\n"
        "4. Briefly state the scope of the figures (what the data covers and excludes).\n"
        "5. If the Retrieved Results are empty or do not contain enough information, "
        "explicitly state that the knowledge graph does not have the required data.\n"
        "6. Keep the tone conversational, clear, and concise (2-4 sentences)."
    )

    user_content = f"{FEW_SHOT_EXAMPLES}\n\n{context_block}\n\n{task_block}" if few_shot else f"{context_block}\n\n{task_block}"
    return [
        {"role": "system", "content": QA_PERSONA},
        {"role": "user", "content": user_content},
    ]


def build_prediction_explainer_prompt(
    driver_name: str,
    race_label: str,
    probability: float,
    threshold: float,
    predicted_podium: bool,
    feature_values: Dict[str, Any],
    top_positive_shap: List[Dict[str, Any]],
    top_negative_shap: List[Dict[str, Any]],
    global_shap_summary: List[str],
    prerace_kg_facts: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Build the non-causal, fan-friendly Milestone 1 prediction explanation prompt."""
    persona = (
        "You are a Formula 1 Broadcast Data Explainer speaking to a non-technical F1 fan. "
        "You explain machine-learning predictions clearly without ever claiming a feature causes a race outcome."
    )
    verdict = "PODIUM (Top 3)" if predicted_podium else "NOT PODIUM (Outside Top 3)"
    context = (
        f"### Context\n"
        f"- Driver & Race: {driver_name} — {race_label}\n"
        f"- Predicted Podium Probability: {probability:.1%} (decision threshold: {threshold:.1%}) -> {verdict}\n"
        f"- Pre-Race Feature Values: {json.dumps(feature_values, default=str)}\n"
        f"- Features Pushing Probability UP (SHAP): {json.dumps(top_positive_shap, default=str)}\n"
        f"- Features Pushing Probability DOWN (SHAP): {json.dumps(top_negative_shap, default=str)}\n"
        f"- Global Model Importance (Milestone 1): {json.dumps(global_shap_summary)}\n"
        f"- Strictly Pre-Race Knowledge Graph Facts: {json.dumps(prerace_kg_facts, default=str)}"
    )
    task = (
        "### Task\n"
        "1. Explain the prediction in plain, fan-friendly English (1 short overview + brief breakdown).\n"
        "2. Clearly name which features pushed the probability UP, which pushed it DOWN, and by roughly how much.\n"
        "3. STRICT NON-CAUSAL RULE: Never say a feature 'causes', 'guarantees', 'makes', or 'leads to' a podium. "
        "Instead say 'the model relies heavily on...', 'is strongly associated with...', or 'pushed the model's estimate up/down'.\n"
        "4. Incorporate the strictly pre-race Knowledge Graph facts if present.\n"
        "5. Do NOT invent any feature, number, or historical fact outside the Context."
    )
    return [
        {"role": "system", "content": persona},
        {"role": "user", "content": f"{context}\n\n{task}"},
    ]