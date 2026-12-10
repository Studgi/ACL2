# src/llm/prompts.py
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

QA_PERSONA = (
    "You are an expert Formula 1 Race Data Analyst and Archivist. "
    "You communicate like a knowledgeable, concise motorsport broadcaster who relies "
    "exclusively on verified database records and never speculates."
)

PREDICTION_FALLBACK_SCOPE_NOTE = (
    "Milestone 1 pre-race podium model output and live local SHAP contributions "
    "(statistical associations only, not causal claims)."
)

# Plain-English F1 phrase mappings for Milestone 1 pre-race features.
# Used both to clarify SHAP feature names in prompts and to evaluate
# explanation fidelity accurately when an LLM paraphrases snake_case names.
FEATURE_PLAIN_PHRASES: Dict[str, Tuple[str, ...]] = {
    "grid_position": (
        "grid position",
        "starting grid",
        "starting position",
        "grid slot",
        "starting slot",
        "pole position",
        "front row",
        "from pole",
        "on pole",
        "starting p",
        "starts p",
        "grid",
    ),
    "grid_missing": (
        "grid missing",
        "pit-lane start",
        "pit lane start",
        "missing grid",
    ),
    "qualifying_position": (
        "qualifying position",
        "qualifying classification",
        "qualifying rank",
        "qualifying result",
        "saturday qualifying",
        "qualified",
        "qualifying",
        "quali",
    ),
    "q1_gap_percent": (
        "q1 gap",
        "q1 pace",
        "fastest q1",
        "qualifying gap",
        "q1 time",
    ),
    "q1_gap_observed": (
        "q1 time observed",
        "q1 observed",
        "recorded q1",
        "q1 gap observed",
    ),
    "reached_q2": (
        "reached q2",
        "made q2",
        "advanced to q2",
        "q2 appearance",
        "q2",
    ),
    "reached_q3": (
        "reached q3",
        "made q3",
        "advanced to q3",
        "top-10 shootout",
        "top 10 shootout",
        "q3 shootout",
        "q3 appearance",
        "q3",
    ),
    "qualifying_missing": (
        "qualifying missing",
        "qualifying data missing",
        "no qualifying",
        "missing qualifying",
    ),
    "driver_form_podium_rate": (
        "driver form podium rate",
        "driver podium rate",
        "recent podium rate",
        "podium rate",
        "recent podiums",
        "podium form",
        "recent driver form",
    ),
    "driver_form_mean_finish": (
        "driver form mean finish",
        "mean finish",
        "average finish",
        "average finishing",
        "recent finishing",
        "recent finish",
        "recent results",
    ),
    "driver_form_quali_gap": (
        "driver form quali gap",
        "mean q1 gap",
        "average q1 gap",
        "recent qualifying pace",
        "qualifying form",
        "quali pace",
        "recent qualifying gap",
    ),
    "driver_career_starts": (
        "career starts",
        "prior career starts",
        "grand prix starts",
        "prior starts",
        "career races",
        "experience",
    ),
    "constructor_form_podium_rate": (
        "constructor form podium rate",
        "constructor podium rate",
        "team podium rate",
        "constructor podium",
        "team podium",
        "constructor form",
        "team form",
        "team's recent form",
        "car form",
    ),
    "constructor_form_mechanical_rate": (
        "constructor form mechanical rate",
        "mechanical dnf rate",
        "mechanical failure",
        "mechanical retirement",
        "mechanical reliability",
        "dnf rate",
        "car reliability",
        "team reliability",
        "reliability",
    ),
    "driver_standing_rank": (
        "driver standing rank",
        "driver championship rank",
        "championship rank",
        "championship position",
        "driver standings",
        "wdc rank",
        "standings rank",
        "championship standing",
    ),
    "driver_standing_points": (
        "driver standing points",
        "driver championship points",
        "championship points",
        "driver points",
        "wdc points",
        "points tally",
        "cumulative points",
    ),
    "driver_standing_missing": (
        "driver standing missing",
        "driver standings missing",
        "season opener",
        "no prior standings",
        "round 1",
    ),
    "constructor_standing_rank": (
        "constructor standing rank",
        "constructor championship rank",
        "constructor rank",
        "constructors championship",
        "constructors' championship",
        "wcc rank",
        "team standings",
        "team rank",
    ),
    "constructor_standing_points": (
        "constructor standing points",
        "constructor championship points",
        "constructor points",
        "wcc points",
        "team points",
    ),
    "constructor_standing_missing": (
        "constructor standing missing",
        "constructor standings missing",
        "season opener",
        "no prior constructor standings",
        "round 1",
    ),
    "round": (
        "season round",
        "round number",
        "race round",
        "championship round",
        "round",
    ),
    "field_size": (
        "field size",
        "number of cars",
        "entrants",
        "grid size",
        "cars starting",
    ),
    "driver_age_years": (
        "driver age",
        "age on race day",
        "years old",
        "age",
    ),
    "is_home": (
        "home grand prix",
        "home race",
        "home gp",
        "home crowd",
        "home soil",
    ),
}

_MISSING_CUE_RE = re.compile(
    r"\b(missing|unavailable|not\s+recorded|no\s+prior|absent|imputed|opener|round\s+1)\b",
    re.I,
)


def feature_mentioned_in_text(feature_name: str, text: str) -> bool:
    """Return True if a Milestone 1 feature name (or plain-English F1 paraphrase) appears in text."""
    lower = text.lower()
    raw_lower = feature_name.lower()
    spaced = raw_lower.replace("_", " ")
    if raw_lower in lower or spaced in lower:
        return True

    is_missing_ind = raw_lower.endswith("_was_missing")
    base_name = raw_lower[: -len("_was_missing")] if is_missing_ind else raw_lower
    phrases = FEATURE_PLAIN_PHRASES.get(base_name, ())

    matched_base = False
    for phrase in phrases:
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lower):
            matched_base = True
            break

    if not is_missing_ind:
        return matched_base
    return matched_base and bool(_MISSING_CUE_RE.search(lower))


def build_prediction_fallback_rows(
    driver_name: str,
    race_label: str,
    probability: float,
    threshold: float,
    predicted_podium: bool,
    top_positive_shap: List[Dict[str, Any]],
    top_negative_shap: List[Dict[str, Any]],
    prerace_kg_facts: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Build structured fallback rows for Prediction View when the LLM API is unavailable."""
    verdict = "PODIUM (Top 3)" if predicted_podium else "Outside Top 3"
    rows: List[Dict[str, Any]] = [
        {
            "Driver": driver_name,
            "Race": race_label,
            "Podium Probability": f"{probability:.1%}",
            "Decision Threshold": f"{threshold:.1%}",
            "Predicted Class": verdict,
        }
    ]
    if top_positive_shap:
        pos_items = [
            f"{item['feature']}={item.get('raw_value')} ({float(item['shap_contribution']):+.4f})"
            for item in top_positive_shap
        ]
        rows.append({"Top Positive SHAP Features (pushed estimate UP)": "; ".join(pos_items)})
    if top_negative_shap:
        neg_items = [
            f"{item['feature']}={item.get('raw_value')} ({float(item['shap_contribution']):+.4f})"
            for item in top_negative_shap
        ]
        rows.append({"Top Negative SHAP Features (pushed estimate DOWN)": "; ".join(neg_items)})
    if prerace_kg_facts:
        rows.append({"Strictly Pre-Race KG Facts": json.dumps(prerace_kg_facts, default=str)})
    return rows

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
    defaulted_features: Optional[Iterable[str]] = None,
) -> List[Dict[str, str]]:
    """Build the non-causal, fan-friendly Milestone 1 prediction explanation prompt.

    `defaulted_features` names the fields the user did not supply, which were filled
    with a placeholder rather than a known value.  They are marked inside the feature
    data itself, not only in the instructions, so the marking cannot be overlooked: an
    imputed `constructor_form_podium_rate` of 0.0 must never be reported as "his team
    has no podiums this season".
    """
    defaulted = set(defaulted_features or ())
    persona = (
        "You are a Formula 1 Broadcast Data Explainer speaking to a non-technical F1 fan. "
        "You explain machine-learning predictions clearly without ever claiming a feature causes a race outcome."
    )
    verdict = "PODIUM (Top 3)" if predicted_podium else "NOT PODIUM (Outside Top 3)"
    labelled_values = {
        name: (
            {"value": value, "status": "DEFAULT PLACEHOLDER - not known for this race"}
            if name in defaulted
            else value
        )
        for name, value in feature_values.items()
    }
    context = (
        f"### Context\n"
        f"- Driver & Race: {driver_name} — {race_label}\n"
        f"- Predicted Podium Probability: {probability:.1%} (decision threshold: {threshold:.1%}) -> {verdict}\n"
        + (
            f"- Placeholder Count: {len(defaulted)} of {len(feature_values)} feature values are "
            f"DEFAULT PLACEHOLDERS, not known facts about this driver or race\n"
            if defaulted
            else "- Placeholder Count: 0 - every feature value below was supplied or looked up\n"
        )
        + f"- Pre-Race Feature Values: {json.dumps(labelled_values, default=str)}\n"
        + f"- Features Pushing Probability UP (SHAP): {json.dumps(top_positive_shap, default=str)}\n"
        + f"- Features Pushing Probability DOWN (SHAP): {json.dumps(top_negative_shap, default=str)}\n"
        + f"- Global Model Importance (Milestone 1): {json.dumps(global_shap_summary)}\n"
        + f"- Strictly Pre-Race Knowledge Graph Facts: {json.dumps(prerace_kg_facts, default=str)}"
    )
    task = (
        "### Task\n"
        "1. Explain the prediction in plain, fan-friendly English (1 short overview + brief breakdown).\n"
        "2. Clearly name the supplied top SHAP features that pushed the probability UP and those that pushed it DOWN "
        "(using plain F1 terms for each feature) and roughly how much they shifted the score.\n"
        "3. STRICT NON-CAUSAL RULE: Never say a feature 'causes', 'caused', 'guarantees', 'forced', 'makes', "
        "'ensures', or 'leads to' a podium. Instead say 'the model relies heavily on...', "
        "'is strongly associated with...', or 'pushed the model's estimate up/down'.\n"
        "4. Incorporate the strictly pre-race Knowledge Graph facts if present.\n"
        "5. Do NOT invent any feature, number, or historical fact outside the Context.\n"
        "6. PLACEHOLDER RULE: any value whose status is 'DEFAULT PLACEHOLDER' was NOT supplied "
        "and is NOT known for this race. Never state it as a fact about the driver, the team or "
        "the season. Do not write things like 'his team has no podiums this season' from a "
        "placeholder. If such a feature appears among the top SHAP contributions, say the model "
        "leaned on an assumed default value and that the real figure was not provided."
    )
    return [
        {"role": "system", "content": persona},
        {"role": "user", "content": f"{context}\n\n{task}"},
    ]