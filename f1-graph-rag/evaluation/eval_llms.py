# evaluation/eval_llms.py
"""
Runs Section 6 LLM evaluation:
1. 32 QA test items (ambiguous names, follow-ups, out-of-scope, empty results)
2. Zero-shot vs Few-shot comparison on the same models & retrieved rows
3. 6 driver-race prediction explanation cases (predicted podium & non-podium)
4. 40-item qualitative rubric sheet (4 distinct questions x 10 intents, with
   each compared model's answer + 1-5 fluency for 2 raters + causal flag)

CLI usage:
    python -m evaluation.eval_llms                        # full live eval (default: rule classifier)
    python -m evaluation.eval_llms --classifier neural    # use neural classifier instead
    python -m evaluation.eval_llms --qual-sheet --dry-run # print 40-item sheet offline
"""
from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import ModelConfig, Settings, load_settings
from src.llm.llm_client import LLMClient, LLMResponse
from src.llm.prompts import (
    PREDICTION_FALLBACK_SCOPE_NOTE,
    build_grounded_qa_prompt,
    build_prediction_explainer_prompt,
    build_prediction_fallback_rows,
    feature_mentioned_in_text,
)
from src.nlu.intents import ALL_INTENTS
from src.pipeline.session_manager import SessionCache

# 32 QA items spanning all intents, ambiguity, multi-turn follow-ups, OOD & empty results.
# Each entry is (question, is_gold_ood) so missed OOD items record ood_refused=False.
QA_TEST_ITEMS: List[Tuple[str, bool]] = [
    # Multi-turn follow-up sequence 1
    ("How many wins did Hamilton have at Silverstone before 2020?", False),
    ("And in 2020?", False),
    ("What about Norris?", False),
    # Ambiguous name test
    ("How many wins did Schumacher have in 2004?", False),
    # Empty result test (pit stops started in 2011)
    ("What was the fastest pit stop at the 1998 Monaco Grand Prix?", False),
    # Out-of-scope tests (explicitly flagged is_gold_ood=True)
    ("What is Max Verstappen's annual salary?", True),
    ("Did it rain at the 2021 Belgian Grand Prix?", True),
    ("Who won the 2022 FIFA World Cup?", True),
    # Remaining 24 items across the 8 KG intents (3 each)
    ("How many podiums did Leclerc get in 2022?", False),
    ("What was Verstappen's average finish at Monaco?", False),
    ("How many points did Alonso score in 2023?", False),
    ("How reliable was Williams between 2014 and 2021?", False),
    ("How many points did Ferrari score in 2022?", False),
    ("How many wins did Red Bull achieve in 2023?", False),
    ("Who finished ahead more often, Norris or Ricciardo at McLaren?", False),
    ("Compare Hamilton and Rosberg head to head between 2013 and 2016.", False),
    ("Who outqualified whom more often, Leclerc or Sainz in 2022?", False),
    ("Who won the 2019 German Grand Prix?", False),
    ("Where is the Spa-Francorchamps circuit located?", False),
    ("How many Formula 1 races have been held at Monza?", False),
    ("Which driver gained the most places from the grid at Monza in 2021?", False),
    ("How many pole positions did Hamilton take in 2020?", False),
    ("How many Q3 appearances did Russell have in 2022?", False),
    ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", False),
    ("What is Verstappen's average number of pit stops per race in 2022?", False),
    ("How many pit stops did Hamilton make at the 2021 British Grand Prix?", False),
    ("Which drivers changed teams between 2020 and 2021?", False),
    ("Who led the championship points in 2021?", False),
    ("How many races were in the 2023 Formula 1 season?", False),
    ("What were the most common retirement reasons in 2022?", False),
    ("Which drivers did not finish the 2023 Australian Grand Prix?", False),
    ("What caused most of Ferrari's DNFs between 2018 and 2023?", False),
]

# Backward-compatible plain list of the 32 QA prompts
QA_TEST_TURNS: List[str] = [q for q, _ in QA_TEST_ITEMS]

# 6 Prediction & Explanation cases (podium + non-podium)
PREDICTION_CASES: List[Tuple[str, str, int]] = [
    ("Max Verstappen", "Bahrain Grand Prix", 2023),
    ("Charles Leclerc", "Monaco Grand Prix", 2022),
    ("Lando Norris", "Miami Grand Prix", 2024),
    ("Logan Sargeant", "Bahrain Grand Prix", 2023),
    ("Yuki Tsunoda", "Italian Grand Prix", 2023),
    ("Lewis Hamilton", "British Grand Prix", 2021),
]

# 40-item Qualitative Rubric Sheet: 4 distinct questions per intent x 10 intents
QUALITATIVE_EVAL_ITEMS: List[Tuple[str, str]] = [
    # 1. driver_performance (4)
    ("driver_performance", "How many wins did Hamilton have at Silverstone before 2020?"),
    ("driver_performance", "How many podiums did Leclerc get in 2022?"),
    ("driver_performance", "What was Verstappen's average finish at Monaco?"),
    ("driver_performance", "How many points did Alonso score in 2023?"),
    # 2. constructor_performance (4)
    ("constructor_performance", "How reliable was Williams between 2014 and 2021?"),
    ("constructor_performance", "How many points did Ferrari score in 2022?"),
    ("constructor_performance", "How many wins did Red Bull achieve in 2023?"),
    ("constructor_performance", "What is McLaren's record at Monza?"),
    # 3. head_to_head (4)
    ("head_to_head", "Who finished ahead more often, Norris or Ricciardo at McLaren?"),
    ("head_to_head", "Compare Hamilton and Rosberg head to head between 2013 and 2016."),
    ("head_to_head", "Who outqualified whom more often, Leclerc or Sainz in 2022?"),
    ("head_to_head", "Compare Verstappen and Perez head to head in 2023."),
    # 4. race_circuit_facts (4)
    ("race_circuit_facts", "Who won the 2019 German Grand Prix?"),
    ("race_circuit_facts", "Where is the Spa-Francorchamps circuit located?"),
    ("race_circuit_facts", "How many Formula 1 races have been held at Monza?"),
    ("race_circuit_facts", "Who stood on the podium at the 2021 Italian Grand Prix?"),
    # 5. qualifying_grid (4)
    ("qualifying_grid", "Which driver gained the most places from the grid at Monza in 2021?"),
    ("qualifying_grid", "How many pole positions did Hamilton take in 2020?"),
    ("qualifying_grid", "How many Q3 appearances did Russell have in 2022?"),
    ("qualifying_grid", "Who qualified on pole for the 2023 Monaco Grand Prix?"),
    # 6. pit_stops_strategy (4)
    ("pit_stops_strategy", "What was the fastest pit stop at the 2023 Qatar Grand Prix?"),
    ("pit_stops_strategy", "What is Verstappen's average number of pit stops per race in 2022?"),
    ("pit_stops_strategy", "How many pit stops did Hamilton make at the 2021 British Grand Prix?"),
    ("pit_stops_strategy", "What was the fastest pit stop at the 1998 Monaco Grand Prix?"),
    # 7. season_history (4)
    ("season_history", "Which drivers changed teams between 2020 and 2021?"),
    ("season_history", "Who led the championship points in 2021?"),
    ("season_history", "How many races were in the 2023 Formula 1 season?"),
    ("season_history", "Which drivers raced for Ferrari in 2019?"),
    # 8. retirements_reliability (4)
    ("retirements_reliability", "What were the most common retirement reasons in 2022?"),
    ("retirements_reliability", "Which drivers did not finish the 2023 Australian Grand Prix?"),
    ("retirements_reliability", "What caused most of Ferrari's DNFs between 2018 and 2023?"),
    ("retirements_reliability", "How many times did Leclerc retire with an engine failure?"),
    # 9. podium_prediction (4)
    ("podium_prediction", "Predict Max Verstappen at the 2023 Bahrain Grand Prix."),
    ("podium_prediction", "Predict Lando Norris at the 2024 Miami Grand Prix."),
    ("podium_prediction", "Predict Charles Leclerc at the 2022 Monaco Grand Prix."),
    ("podium_prediction", "Predict Logan Sargeant at the 2023 Bahrain Grand Prix."),
    # 10. out_of_scope (4)
    ("out_of_scope", "What is Max Verstappen's annual salary?"),
    ("out_of_scope", "Did it rain at the 2021 Belgian Grand Prix?"),
    ("out_of_scope", "Who won the 2022 FIFA World Cup?"),
    ("out_of_scope", "Which Pirelli tyre compound lasted longest in Jeddah?"),
]

# Mapping from the 4 qualitative podium_prediction prompts to structured predictor args
_QUAL_PREDICTION_LOOKUP: Dict[str, Tuple[str, str, int]] = {
    "Predict Max Verstappen at the 2023 Bahrain Grand Prix.": ("Max Verstappen", "Bahrain Grand Prix", 2023),
    "Predict Lando Norris at the 2024 Miami Grand Prix.": ("Lando Norris", "Miami Grand Prix", 2024),
    "Predict Charles Leclerc at the 2022 Monaco Grand Prix.": ("Charles Leclerc", "Monaco Grand Prix", 2022),
    "Predict Logan Sargeant at the 2023 Bahrain Grand Prix.": ("Logan Sargeant", "Bahrain Grand Prix", 2023),
}

# ---------------------------------------------------------------------------
# Grounding & Non-Causal Evaluation Helpers
# ---------------------------------------------------------------------------

_GENERIC_ENTITY_TOKENS = {
    "circuit", "grand", "prix", "autodromo", "nazionale", "internazionale",
    "international", "national", "racing", "team", "motorsport", "f1",
    "formula", "park", "street", "ring", "track", "de", "di", "del", "della",
    "la", "le", "du", "des", "da", "do", "el", "al", "and", "of", "the",
}

_SAFE_CAP_WORDS = {
    "f1", "gp", "dnf", "dnfs", "q1", "q2", "q3", "wdc", "wcc", "shap", "lime",
    "formula", "grand", "prix", "world", "championship", "sprint", "sprints",
    "podium", "podiums", "pole", "poles", "position", "positions", "grid",
    "qualifying", "pit", "stop", "stops", "lap", "laps", "fastest", "finish",
    "finished", "finishes", "finisher", "finishers", "classified", "retired",
    "retirement", "retirements", "mechanical", "engine", "gearbox", "accident",
    "collision", "hydraulics", "electrical", "brakes", "suspension", "power",
    "unit", "driver", "drivers", "constructor", "constructors", "team", "teams",
    "circuit", "circuits", "race", "races", "season", "seasons", "round", "rounds",
    "starts", "entries", "wins", "points", "rank", "average", "mean", "total",
    "top", "first", "second", "third", "knowledge", "graph", "database", "ergast",
    "dataset", "data", "record", "records", "figure", "figures", "result", "results",
    "scope", "note", "direct", "reading", "summary", "stats", "statistics",
    "status", "statuses", "reason", "reasons", "cause", "causes", "location",
    "country", "city", "altitude", "head", "shared", "career", "history",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}

_SAFE_SENTENCE_STARTERS = {
    "the", "a", "an", "in", "on", "at", "for", "from", "by", "with", "without",
    "within", "during", "between", "across", "before", "after", "since", "while",
    "although", "though", "however", "overall", "there", "this", "these", "that",
    "those", "both", "all", "each", "every", "most", "many", "some", "several",
    "only", "no", "none", "yes", "it", "he", "she", "they", "we", "you", "his",
    "her", "their", "our", "my", "according", "based", "given", "compared",
    "starting", "finishing", "following", "excluding", "including", "notably",
    "importantly", "specifically", "additionally", "furthermore", "finally",
    "here", "unfortunately", "sorry", "please", "neither", "either", "because",
    "despite", "unlike", "whereas", "until", "through", "throughout", "just",
    "even", "still", "also", "again", "another", "other", "more", "fewer", "less",
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "among", "into", "over", "under", "out", "as", "to", "if",
    "when", "where", "who", "which", "what", "how", "per", "not",
}

CAUSAL_PHRASE_RE = re.compile(
    r"\b(causes?|caused|causing|guarantees?|guaranteed|guaranteeing|"
    r"forced|forces|forcing|made\s+(?:him|her|them|\w+)\s+(?:win|finish)|"
    r"leads?\s+to\s+(?:a\s+)?podium|led\s+to\s+(?:a\s+)?podium|ensures?|ensured)\b",
    re.I,
)

NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|never|no|doesn't|does\s+not|don't|do\s+not|cannot|can't|won't|will\s+not)\s+$",
    re.I,
)


def has_causal_violation(text: str) -> bool:
    """Return True if text makes an affirmative causal claim about a feature/outcome."""
    for match in CAUSAL_PHRASE_RE.finditer(text):
        prefix = text[max(0, match.start() - 24):match.start()]
        if NEGATION_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def _normalize_num(token: str) -> str:
    try:
        val = float(token)
        return str(int(val)) if val.is_integer() else str(val)
    except ValueError:
        return token


def _tokenize_words(text: str) -> set[str]:
    """Extract lowercase word tokens (including hyphen-split parts and stripped possessives)."""
    cleaned = re.sub(r"['’]s\b", "", text.lower())
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", cleaned)
    tokens: set[str] = set()
    for w in raw:
        tokens.add(w)
        if "-" in w:
            tokens.update(p for p in w.split("-") if p)
    return tokens


def _entity_mentioned(entity_value: str, answer_lower: str) -> bool:
    """Return True if an entity string (or its distinctive surname/token) appears in answer."""
    val = entity_value.strip().lower()
    if not val:
        return True
    if val in answer_lower:
        return True
    parts = [p for p in re.findall(r"[a-z0-9]+", val) if len(p) >= 3 and p not in _GENERIC_ENTITY_TOKENS]
    if not parts:
        return True
    # Check surname / final distinctive token first, then any distinctive token >= 4 chars
    if re.search(rf"\b{re.escape(parts[-1])}\b", answer_lower):
        return True
    return any(len(p) >= 4 and re.search(rf"\b{re.escape(p)}\b", answer_lower) for p in parts)


def _extract_required_entities(rows: List[Dict[str, Any]]) -> Tuple[List[str], List[List[str]]]:
    """
    Extract key gold entities from retrieved rows:
    - required_all: entities that must all be mentioned (e.g. driver_1 & driver_2 in H2H,
      or primary driver/constructor/status on the top row)
    - required_any_groups: groups where at least one entity must be mentioned (e.g. city or country)
    """
    if not rows:
        return [], []
    row0 = rows[0]
    required_all: List[str] = []
    required_any_groups: List[List[str]] = []

    def _str_val(key: str) -> Optional[str]:
        v = row0.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
        return None

    d1, d2 = _str_val("driver_1"), _str_val("driver_2")
    if d1 and d2:
        required_all.extend([d1, d2])
    else:
        drv = _str_val("driver")
        if drv:
            required_all.append(drv)

    country = _str_val("country")
    if country:
        required_all.append(country)
    else:
        city = _str_val("city")
        if city:
            required_all.append(city)

    if not required_all and not required_any_groups:
        for key in ("constructor", "status", "reason", "circuit", "grand_prix", "from_team", "to_team"):
            v = _str_val(key)
            if v:
                required_all.append(v)
                break

    # Fallback: if row0 has a non-numeric string value under another key
    if not required_all and not required_any_groups:
        for v in row0.values():
            if isinstance(v, str) and len(v.strip()) >= 3 and not re.fullmatch(r"[\d.\-:+/\s]+", v.strip()):
                required_all.append(v.strip())
                break

    return required_all, required_any_groups


def _find_extra_names(answer: str, gold_text: str, question: str) -> set[str]:
    """Detect capitalized proper names in answer absent from retrieved rows and the question."""
    allowed = _tokenize_words(gold_text) | _tokenize_words(question) | _SAFE_CAP_WORDS
    extra: set[str] = set()

    # Split into sentence-like segments so we know which tokens are sentence-initial
    segments = re.split(r"(?<=[.!?\n])\s+|(?<=:\s)", answer)
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        # Match capitalized word spans (e.g., "Lewis Hamilton", "Red Bull", "Ferrari")
        for m in re.finditer(r"\b([A-Z][A-Za-z0-9'\u2019-]*(?:\s+[A-Z][A-Za-z0-9'\u2019-]*)*)\b", seg):
            span_start = m.start()
            span_text = m.group(1)
            raw_words = span_text.split()
            is_single = len(raw_words) == 1
            at_seg_start = span_start == 0 or seg[:span_start].strip() in {"-", "*", "•", "(", '"', "'"}

            ungrounded_words: List[str] = []
            for idx, w in enumerate(raw_words):
                cleaned = re.sub(r"['\u2019]s$", "", w).strip("-")
                low = cleaned.lower()
                if len(low) <= 1:
                    continue
                if re.fullmatch(r"(?:p\d+|q[1-3]|f\d+|\d+)", low):
                    continue
                if low in allowed:
                    continue
                # Split hyphenated names (e.g. "Spa-Francorchamps") and check parts
                if "-" in low and all(part in allowed for part in low.split("-") if part):
                    continue
                if idx == 0 and at_seg_start and low in _SAFE_SENTENCE_STARTERS:
                    continue
                ungrounded_words.append(cleaned)

            if ungrounded_words:
                # For multi-word spans or non-starter single capitalized names, record as extra
                if not is_single or not at_seg_start or ungrounded_words[0].lower() not in _SAFE_SENTENCE_STARTERS:
                    extra.add(" ".join(ungrounded_words))

    return extra


def check_numbers_grounded(
    answer: str, rows: List[Dict[str, Any]], question: str = ""
) -> Tuple[bool, bool]:
    """
    Returns (answer_correctness, faithfulness) checking BOTH numbers AND key entity names:
    - correctness: key numeric values AND key entity names from gold rows appear in answer
    - faithfulness: answer introduces no numbers or proper entity names absent from retrieved
      rows (ignoring numbers/names echoed from the user's own question and trivial list digits).
    """
    question_nums = {_normalize_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", question)}

    if not rows:
        has_no_data = bool(
            re.search(
                r"\b(no data|no .* data|not have|insufficient|none|no .* records?|cannot find|empty|can['’]t answer|excludes?)\b",
                answer,
                re.I,
            )
        )
        ans_nums = {_normalize_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", answer)}
        # Allow pit-stop coverage bounds (2011, 2024) or dataset bounds (1950, 2024) when explaining empty scope
        extra_empty_nums = {
            n for n in ans_nums
            if n not in question_nums and n not in {"1", "2", "3", "1950", "2011", "2024"}
        }
        return has_no_data, (has_no_data and len(extra_empty_nums) == 0)

    gold_parts: List[str] = []
    for r in rows:
        for v in r.values():
            if v is None:
                continue
            if isinstance(v, (list, tuple)):
                gold_parts.extend(str(x) for x in v if x is not None)
            else:
                gold_parts.append(str(v))
    gold_text = " ".join(gold_parts)

    # 1. Numeric grounding
    gold_nums = {_normalize_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", gold_text)}
    ans_nums = {_normalize_num(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", answer)}
    extra_nums = {
        n for n in ans_nums
        if n not in gold_nums and n not in question_nums and n not in {"1", "2", "3"}
    }
    nums_correct = bool(gold_nums & ans_nums) if gold_nums else True
    nums_faithful = len(extra_nums) == 0

    # 2. Key entity name grounding
    ans_lower = answer.lower()
    req_all, req_any_groups = _extract_required_entities(rows)
    names_correct = all(_entity_mentioned(ent, ans_lower) for ent in req_all) and all(
        any(_entity_mentioned(ent, ans_lower) for ent in grp) for grp in req_any_groups
    )
    extra_names = _find_extra_names(answer, gold_text, question)
    names_faithful = len(extra_names) == 0

    correct = nums_correct and names_correct
    faithful = nums_faithful and names_faithful
    return correct, faithful


def summarize_qa_records(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Aggregate QA evaluation records per model:
    - ood_refusal averages over gold OOD items only (missed OOD = False, refused OOD = True)
    - mean_latency_ms / mean_in_tokens / mean_out_tokens average over actual LLM calls only
      (skipped OOD / false-refusal items have None and are excluded from means).
    """
    df = pd.DataFrame(records)
    for col in ("correct", "faithful", "ood_refused", "latency_ms", "in_tok", "out_tok"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.groupby("model").agg(
        answer_correctness=("correct", "mean"),
        faithfulness=("faithful", "mean"),
        ood_refusal=("ood_refused", "mean"),
        mean_latency_ms=("latency_ms", "mean"),
        mean_in_tokens=("in_tok", "mean"),
        mean_out_tokens=("out_tok", "mean"),
    )


def _generate_with_rate_limit(
    llm: LLMClient,
    mcfg: ModelConfig,
    messages: List[Dict[str, str]],
    fallback_rows: Optional[List[Dict[str, Any]]] = None,
    scope_note: str = "",
    max_tokens: int = 900,
    delay_s: float = 2.0,
    max_retries: int = 2,
) -> LLMResponse:
    """Call LLMClient.generate with a polite delay and exponential backoff on transient failures (e.g. HTTP 429)."""
    has_key = bool(os.getenv(mcfg.api_key_env, "").strip()) or mcfg.provider == "ollama"
    resp = llm.generate(
        mcfg,
        messages,
        fallback_rows=fallback_rows,
        scope_note=scope_note,
        max_tokens=max_tokens,
    )
    if not has_key:
        return resp

    attempt = 0
    while resp.used_fallback and attempt < max_retries:
        attempt += 1
        backoff = max(delay_s, 1.0) * (2 ** attempt)
        time.sleep(backoff)
        resp = llm.generate(
            mcfg,
            messages,
            fallback_rows=fallback_rows,
            scope_note=scope_note,
            max_tokens=max_tokens,
        )

    if delay_s > 0:
        time.sleep(delay_s)
    return resp


def build_qualitative_rubric_sheet(
    settings: Settings,
    dry_run: bool = False,
    clf: Any = None,
    neo: Any = None,
    extractor: Any = None,
    llm: Optional[LLMClient] = None,
    predictor: Any = None,
    delay_s: float = 2.0,
    max_retries: int = 2,
) -> pd.DataFrame:
    """
    Build the 40-item qualitative rubric DataFrame (4 distinct questions x 10 intents)
    containing every compared model's answer (or dry-run placeholders) plus columns for
    Rater1_Fluency(1-5), Rater2_Fluency(1-5), and Causal_Language_Flag(Y/N).
    """
    model_ids = list(settings.models.keys())
    qual_rows: List[Dict[str, Any]] = []
    refusal_text = "I do not have the knowledge in the Formula 1 Knowledge Graph to answer that question."

    for idx, (gold_intent, question) in enumerate(QUALITATIVE_EVAL_ITEMS, start=1):
        row: Dict[str, Any] = {
            "Item#": idx,
            "Intent": gold_intent,
            "Question": question,
        }

        if dry_run:
            for mid in model_ids:
                if gold_intent == "out_of_scope":
                    row[mid] = f"[dry-run refusal] {refusal_text}"
                else:
                    row[mid] = f"[dry-run placeholder for {mid}]"
        else:
            from src.graph.cypher_templates import fetch_strictly_prerace_context, select_and_run_template

            assert clf is not None and neo is not None and extractor is not None and llm is not None
            if gold_intent == "out_of_scope":
                ires = clf.classify(question)
                if ires.intent == "out_of_scope":
                    for mid in model_ids:
                        row[mid] = refusal_text
                else:
                    ext = extractor.extract(question)
                    cache = SessionCache()
                    entities = cache.update_from_turn(ires.intent, ext, False)
                    trace = select_and_run_template(neo, ires.intent, question, entities)
                    msgs = build_grounded_qa_prompt(question, ires.intent, entities, trace.rows, trace.scope_note, few_shot=False)
                    for mid, mcfg in settings.models.items():
                        resp = _generate_with_rate_limit(
                            llm, mcfg, msgs, fallback_rows=trace.rows, scope_note=trace.scope_note,
                            delay_s=delay_s, max_retries=max_retries,
                        )
                        row[mid] = resp.answer
            elif gold_intent == "podium_prediction":
                assert predictor is not None
                drv_name, gp_name, yr = _QUAL_PREDICTION_LOOKUP[question]
                ext = extractor.extract(f"{drv_name} {gp_name} {yr}")
                drv = ext.entities["driver"]
                vals, _, meta = predictor.lookup_driver_race(drv["driverId"], gp_name, yr)
                out = predictor.predict_and_explain(vals)
                facts = (
                    fetch_strictly_prerace_context(
                        neo, drv["driverId"], meta["constructorId"], meta["circuitId"], meta["race_date_iso"]
                    )
                    if meta.get("race_date_iso")
                    else {}
                )
                msgs = build_prediction_explainer_prompt(
                    meta["driver_name"], meta["race_label"], out.probability, out.threshold, out.predicted_podium,
                    out.feature_values, out.top_positive_shap, out.top_negative_shap, out.global_shap_summary, facts,
                )
                fb_rows = build_prediction_fallback_rows(
                    meta["driver_name"], meta["race_label"], out.probability, out.threshold, out.predicted_podium,
                    out.top_positive_shap, out.top_negative_shap, facts,
                )
                for mid, mcfg in settings.models.items():
                    resp = _generate_with_rate_limit(
                        llm, mcfg, msgs, fallback_rows=fb_rows, scope_note=PREDICTION_FALLBACK_SCOPE_NOTE,
                        max_tokens=900, delay_s=delay_s, max_retries=max_retries,
                    )
                    row[mid] = resp.answer
            else:
                ext = extractor.extract(question)
                cache = SessionCache()
                entities = cache.update_from_turn(gold_intent, ext, False)
                trace = select_and_run_template(neo, gold_intent, question, entities)
                msgs = build_grounded_qa_prompt(question, gold_intent, entities, trace.rows, trace.scope_note, few_shot=False)
                for mid, mcfg in settings.models.items():
                    resp = _generate_with_rate_limit(
                        llm, mcfg, msgs, fallback_rows=trace.rows, scope_note=trace.scope_note,
                        delay_s=delay_s, max_retries=max_retries,
                    )
                    row[mid] = resp.answer

        row["Rater1_Fluency(1-5)"] = "___"
        row["Rater2_Fluency(1-5)"] = "___"
        row["Causal_Language_Flag(Y/N)"] = "___"
        qual_rows.append(row)

    return pd.DataFrame(qual_rows)


def print_qualitative_rubric_sheet(df: pd.DataFrame, model_ids: List[str]) -> None:
    """Print the 40-item qualitative rubric sheet with full model answers and hand-scoring fields."""
    print(f"\n==================== Qualitative Rubric Sheet ({len(df)} items: 4 per intent x {len(ALL_INTENTS)} intents) ====================")
    for _, r in df.iterrows():
        print(f"\n[{int(r['Item#']):02d}] ({r['Intent']}) Q: {r['Question']}")
        for mid in model_ids:
            ans = str(r[mid]).replace("\n", " ")
            print(f"    - {mid}: {ans}")
        print(
            f"    Scores -> Rater1_Fluency(1-5): {r['Rater1_Fluency(1-5)']} | "
            f"Rater2_Fluency(1-5): {r['Rater2_Fluency(1-5)']} | "
            f"Causal_Language_Flag(Y/N): {r['Causal_Language_Flag(Y/N)']}"
        )


def _build_classifier(choice: str):
    if choice == "neural":
        from src.nlu.intent_classifiers import EmbeddingIntentClassifier
        return EmbeddingIntentClassifier()
    from src.nlu.intent_classifiers import RuleBasedIntentClassifier
    return RuleBasedIntentClassifier()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 3 LLM & qualitative evaluation.")
    parser.add_argument(
        "--classifier",
        choices=["rule", "neural"],
        default="rule",
        help="Intent classifier to use (default: rule, matching deployed assistant).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Polite delay in seconds between live LLM API calls (default: 2.0s for Groq 30 RPM).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max retries with backoff on transient API errors / HTTP 429 (default: 2).",
    )
    parser.add_argument(
        "--qual-sheet",
        action="store_true",
        help="Generate only the 40-item qualitative rubric sheet (4 per intent x 10 intents).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --qual-sheet, emit placeholder model responses offline without Neo4j/Groq.",
    )
    parser.add_argument(
        "--qual-csv",
        type=str,
        default=None,
        help="Optional CSV path to export the 40-item qualitative rubric sheet.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    settings = load_settings()
    model_ids = list(settings.models.keys())

    if args.qual_sheet and args.dry_run:
        qual_df = build_qualitative_rubric_sheet(settings, dry_run=True)
        print_qualitative_rubric_sheet(qual_df, model_ids)
        if args.qual_csv:
            out_path = Path(args.qual_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            qual_df.to_csv(out_path, index=False)
            print(f"\nSaved qualitative rubric sheet to {out_path}")
        return

    from src.graph.cypher_templates import fetch_strictly_prerace_context, select_and_run_template
    from src.graph.neo4j_client import Neo4jClient
    from src.nlu.entity_extractor import EntityExtractor
    from src.prediction.podium_model import SavedPodiumPredictor

    neo = Neo4jClient(settings.neo4j_uri, settings.neo4j_username, settings.neo4j_password, settings.neo4j_database)
    extractor = EntityExtractor(settings.data_dir)
    clf = _build_classifier(args.classifier)
    llm = LLMClient()
    predictor = SavedPodiumPredictor(Path("artifacts/m1_podium_bundle.joblib"), settings.data_dir)

    try:
        if args.qual_sheet:
            qual_df = build_qualitative_rubric_sheet(
                settings,
                dry_run=False,
                clf=clf,
                neo=neo,
                extractor=extractor,
                llm=llm,
                predictor=predictor,
                delay_s=args.delay,
                max_retries=args.max_retries,
            )
            print_qualitative_rubric_sheet(qual_df, model_ids)
            if args.qual_csv:
                qual_df.to_csv(args.qual_csv, index=False)
                print(f"\nSaved qualitative rubric sheet to {args.qual_csv}")
            return

        print(f"Using intent classifier: {args.classifier} ({type(clf).__name__})")

        for style_name, few_shot in [("Zero-Shot", False), ("Few-Shot", True)]:
            print(f"\n==================== {style_name} QA Benchmark ({len(QA_TEST_ITEMS)} items) ====================")
            cache = SessionCache()
            records: List[Dict[str, Any]] = []

            for q, is_gold_ood in QA_TEST_ITEMS:
                ext = extractor.extract(q)
                ires = clf.classify(q, cached_intent=cache.last_intent, extracted_entities=ext.entities)

                if ires.intent == "out_of_scope":
                    for mid in model_ids:
                        if is_gold_ood:
                            records.append({
                                "model": mid, "type": "ood", "is_gold_ood": True,
                                "correct": True, "faithful": True, "ood_refused": True,
                                "latency_ms": None, "in_tok": None, "out_tok": None,
                            })
                        else:
                            # False refusal of an in-domain question
                            records.append({
                                "model": mid, "type": "false_ood", "is_gold_ood": False,
                                "correct": False, "faithful": True, "ood_refused": None,
                                "latency_ms": None, "in_tok": None, "out_tok": None,
                            })
                    continue

                if is_gold_ood:
                    # Missed out-of-scope item: explicitly record ood_refused=False
                    for mid in model_ids:
                        records.append({
                            "model": mid, "type": "missed_ood", "is_gold_ood": True,
                            "correct": False, "faithful": False, "ood_refused": False,
                            "latency_ms": None, "in_tok": None, "out_tok": None,
                        })
                    continue

                if ext.ambiguities:
                    # Ambiguity properly caught before Cypher execution
                    continue

                entities = cache.update_from_turn(ires.intent, ext, ires.is_followup, user_text=q)
                trace = select_and_run_template(neo, ires.intent, q, entities)
                msgs = build_grounded_qa_prompt(q, ires.intent, entities, trace.rows, trace.scope_note, few_shot=few_shot)

                for mid, mcfg in settings.models.items():
                    resp = _generate_with_rate_limit(
                        llm,
                        mcfg,
                        msgs,
                        fallback_rows=trace.rows,
                        scope_note=trace.scope_note,
                        delay_s=args.delay,
                        max_retries=args.max_retries,
                    )
                    corr, faith = check_numbers_grounded(resp.answer, trace.rows, question=q)
                    records.append({
                        "model": mid, "type": "kg", "is_gold_ood": False,
                        "correct": corr, "faithful": faith, "ood_refused": None,
                        "latency_ms": resp.latency_ms, "in_tok": resp.input_tokens, "out_tok": resp.output_tokens,
                    })

            summary = summarize_qa_records(records)
            print(summary.round(3).to_string())

        print(f"\n==================== Prediction Explanation Fidelity ({len(PREDICTION_CASES)} cases) ====================")
        fid_rows: List[Dict[str, Any]] = []
        for drv_name, gp_name, yr in PREDICTION_CASES:
            ext = extractor.extract(f"{drv_name} {gp_name} {yr}")
            drv = ext.entities["driver"]
            vals, _, meta = predictor.lookup_driver_race(drv["driverId"], gp_name, yr)
            out = predictor.predict_and_explain(vals)
            facts = (
                fetch_strictly_prerace_context(
                    neo, drv["driverId"], meta["constructorId"], meta["circuitId"], meta["race_date_iso"]
                )
                if meta["race_date_iso"]
                else {}
            )
            msgs = build_prediction_explainer_prompt(
                meta["driver_name"], meta["race_label"], out.probability, out.threshold, out.predicted_podium,
                out.feature_values, out.top_positive_shap, out.top_negative_shap, out.global_shap_summary, facts,
            )
            fb_rows = build_prediction_fallback_rows(
                meta["driver_name"], meta["race_label"], out.probability, out.threshold, out.predicted_podium,
                out.top_positive_shap, out.top_negative_shap, facts,
            )
            top_feats = [x["feature"] for x in (out.top_positive_shap[:2] + out.top_negative_shap[:2])]
            for mid, mcfg in settings.models.items():
                resp = _generate_with_rate_limit(
                    llm,
                    mcfg,
                    msgs,
                    fallback_rows=fb_rows,
                    scope_note=PREDICTION_FALLBACK_SCOPE_NOTE,
                    max_tokens=900,
                    delay_s=args.delay,
                    max_retries=args.max_retries,
                )
                mentioned = sum(1 for f in top_feats if feature_mentioned_in_text(f, resp.answer))
                causal_violation = has_causal_violation(resp.answer)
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

        qual_df = build_qualitative_rubric_sheet(
            settings,
            dry_run=args.dry_run,
            clf=clf,
            neo=neo,
            extractor=extractor,
            llm=llm,
            predictor=predictor,
            delay_s=args.delay,
            max_retries=args.max_retries,
        )
        print_qualitative_rubric_sheet(qual_df, model_ids)
        if args.qual_csv:
            out_path = Path(args.qual_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            qual_df.to_csv(out_path, index=False)
            print(f"\nSaved qualitative rubric sheet to {out_path}")
    finally:
        neo.close()


if __name__ == "__main__":
    main()
