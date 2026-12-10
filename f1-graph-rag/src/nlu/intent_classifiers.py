# src/nlu/intent_classifiers.py
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.nlu.entity_extractor import CIRCUIT_ALIASES, CONSTRUCTOR_ALIASES
from src.nlu.intents import ALL_INTENTS, INTENT_SPECS


VALID_INTENTS = frozenset(ALL_INTENTS)


@dataclass
class IntentResult:
    intent: str
    confidence: float
    second_best_intent: Optional[str] = None
    second_best_score: float = 0.0
    needs_rephrase: bool = False
    is_followup: bool = False
    reason: str = ""
    latency_ms: float = 0.0


# Short follow-up patterns that carry no new intent of their own
FOLLOWUP_PATTERNS = [
    re.compile(r"^(and\s+)?(what\s+about|how\s+about)\b", re.I),
    re.compile(r"^(and\s+)?(in\s+)?(19[5-9]\d|20[0-2]\d)\s*\??$", re.I),
    re.compile(r"^(and\s+)?(at|for)\s+[\w\s\-]+\??$", re.I),
    re.compile(r"^(same|now)\s+(for|at|in)\b", re.I),
    re.compile(r"^what\s+if\b", re.I),
]

PRONOUN_FOLLOWUP_RE = re.compile(r"\b(he|his|him|they|their|them|there)\b", re.I)

_NON_FOLLOWUP_QUESTION_RE = re.compile(
    r"\b(who|what|where|when|why|how|which|is|are|was|were|did|do|does|will|would|"
    r"could|can|won|win|wins|predict|prediction|forecast|tell|list|show|compare|"
    r"give|explain|count|score|recommend)\b",
    re.I,
)

_FOLLOWUP_CONNECTORS = {
    "and", "in", "at", "for", "of", "the", "vs", "versus", "or", "to",
    # Temporal prepositions, so a bare "after 2019" or "since 2020" is recognised as a
    # follow-up that replaces the year window. Without these the connector check left
    # "after" in the token list, it matched no known F1 entity, and a perfectly good
    # follow-up was reclassified as out of scope.
    "after", "before", "since", "until", "through", "from", "between", "during",
}
_YEAR_TOKEN_RE = re.compile(r"^(19[5-9]\d|20[0-2]\d)$")


def _norm_token(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]", " ", ascii_only.lower()).strip()


def _find_data_dir() -> Optional[Path]:
    root = Path(__file__).resolve().parents[2]
    for candidate in (root / "data", root, root.parent / "data", root.parent):
        if (candidate / "drivers.csv").exists():
            return candidate
    return None


@lru_cache(maxsize=1)
def _load_f1_entity_tokens() -> frozenset[str]:
    """Load known F1 driver, constructor, and circuit tokens for entity-only follow-up checks."""
    tokens: set[str] = set()
    for alias in list(CONSTRUCTOR_ALIASES.keys()) + list(CONSTRUCTOR_ALIASES.values()):
        tokens.update(w for w in _norm_token(alias).split() if len(w) >= 2)
    for alias in list(CIRCUIT_ALIASES.keys()) + list(CIRCUIT_ALIASES.values()):
        tokens.update(w for w in _norm_token(alias).split() if len(w) >= 2)

    data_dir = _find_data_dir()
    if data_dir is not None:
        csv_specs = (
            ("drivers.csv", ("forename", "surname")),
            ("constructors.csv", ("name",)),
            ("circuits.csv", ("name", "location", "country")),
        )
        for fname, cols in csv_specs:
            path = data_dir / fname
            if not path.exists():
                continue
            try:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        for col in cols:
                            val = row.get(col, "")
                            for w in _norm_token(val).split():
                                if len(w) >= 3:
                                    tokens.add(w)
            except OSError:
                continue

    # Exclude generic English question/stop words even if they appear in a circuit/driver name
    tokens -= {
        "who", "what", "where", "when", "why", "how", "which", "is", "are", "was",
        "were", "did", "do", "does", "will", "would", "could", "can", "the", "and",
        "for", "from", "with", "that", "this", "driver", "race", "circuit", "park",
        "grand", "prix", "international", "national", "street", "ring", "track",
    }
    return frozenset(tokens)


def _has_ood_trigger(text: str) -> bool:
    return any(regex.search(text) for regex, _ in RULE_PATTERNS["out_of_scope"])


def _has_non_entity_intent_trigger(text: str) -> bool:
    """Return True if text matches any non-constructor-name intent rule."""
    for intent, patterns in RULE_PATTERNS.items():
        if intent == "out_of_scope":
            continue
        for regex, _ in patterns:
            if intent == "constructor_performance" and regex.pattern == TEAM_NAME_RE:
                continue
            if regex.search(text):
                return True
    return False


def is_implicit_followup(
    text: str,
    cached_intent: Optional[str],
    extracted_entities: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Detect follow-ups that reuse the cached intent instead of naming a new one.
    Matches ONLY:
      1. Explicit follow-up syntax ("and in 2020?", "what about Norris?", "same for..."), OR
      2. Pure F1 entity-only replies (<= 3 words of known year/driver/constructor/circuit
         tokens with no question words, intent keywords, or OOD triggers).
    """
    if not cached_intent or cached_intent == "out_of_scope":
        return False
    cleaned = text.strip()
    if not cleaned or _has_ood_trigger(cleaned):
        return False

    if any(p.search(cleaned) for p in FOLLOWUP_PATTERNS):
        # Explicit follow-up syntax ("what about ...", "and in ...") still has to
        # yield when the message names a DIFFERENT intent: the brief keeps the
        # cached intent only for a follow-up "that does not name a new intent".
        # Without this, "What about his pit stops in Monaco?" silently stayed on
        # the cached driver_performance intent and never reached pit_stops_strategy.
        return not _has_non_entity_intent_trigger(cleaned)

    # Short replies without explicit follow-up phrasing must consist purely of F1 entity tokens
    raw_words = cleaned.rstrip("?!.").split()
    if not raw_words or len(raw_words) > 3:
        return False
    if _NON_FOLLOWUP_QUESTION_RE.search(cleaned) or _has_non_entity_intent_trigger(cleaned):
        return False

    norm_words = [w for w in _norm_token(cleaned).split() if w not in _FOLLOWUP_CONNECTORS]
    if not norm_words:
        return False

    # Build allowed entity tokens from explicit extraction (if provided) + known F1 vocabulary
    known_tokens = set(_load_f1_entity_tokens())
    if extracted_entities:
        for val in extracted_entities.values():
            if isinstance(val, dict):
                for v in val.values():
                    if isinstance(v, str):
                        known_tokens.update(_norm_token(v).split())
            elif isinstance(val, (str, int)):
                known_tokens.update(_norm_token(str(val)).split())

    return all(bool(_YEAR_TOKEN_RE.match(w)) or w in known_tokens for w in norm_words)


# ---------------------------------------------------------------------------
# Approach 1: Rule-Based Intent Classifier (keywords + paraphrase patterns)
# ---------------------------------------------------------------------------

TEAM_NAME_RE = (
    r"\b(ferrari|mercedes|red\s*bull(?!\s+ring\b)|mclaren|williams|renault|alpine|haas|sauber|"
    r"aston\s*martin|alphatauri|alpha\s*tauri|toro\s*rosso|lotus|jordan|benetton|"
    r"brawn|force\s*india|racing\s*point|minardi|tyrrell|brabham|march)\b"
)

RULE_PATTERNS: Dict[str, List[Tuple[re.Pattern, float]]] = {
    "podium_prediction": [
        # Require prediction/forecast/probability/future-modal intent words;
        # bare "podium" / "top 3" must NOT fire on factual historical questions.
        (re.compile(r"\b(predict|prediction|forecast|probability|chance|chances|likelihood|likely|odds)\b", re.I), 2.2),
        (re.compile(r"\b(predict|prediction|forecast|probability|chance|chances|likelihood|likely|odds|estimate)\b.*\b(podium|top\s*3|top\s+three)\b", re.I), 2.4),
        (re.compile(r"\b(podium|top\s*3|top\s+three)\b.*\b(model|probability|chances?|odds|prediction|forecast|likelihood)\b", re.I), 3.4),
        # "rostrum" and "end up" are only accepted alongside a future modal, so a
        # past-tense question ("how many times did Bottas stand on the rostrum in
        # 2020?") still belongs to driver_performance rather than the prediction path.
        (re.compile(r"\b(will|would|could|can|how\s+likely)\b.*\b(finish|reach|make|get|be|end\s+up)\b.*\b(podium|top\s*3|top\s+three|rostrum)\b", re.I), 3.4),
        (re.compile(r"^\s*(predict|run\s+the\s+podium|estimate)\b", re.I), 3.4),
    ],
    "out_of_scope": [
        (re.compile(r"\b(salary|net\s+worth|contract|wife|girlfriend|married|gossip|instagram|height|weight)\b", re.I), 3.0),
        (re.compile(r"\b(weather|rain|temperature|tyre|tire|compound|softs?|mediums?|hards?|safety\s+car|drs|overtakes?)\b", re.I), 3.0),
        (re.compile(r"\b(football|soccer|basketball|nba|fifa|world\s+cup|cricket|recipe|cook|python\s+code|movie|bitcoin)\b", re.I), 3.5),
    ],
    "head_to_head": [
        (re.compile(r"\b(head[\s\-]to[\s\-]head|h2h|versus|vs\.?|compare|comparison)\b", re.I), 3.0),
        (re.compile(r"\b(finished?\s+ahead|beat|outperform\w*|outqualif\w*|outscor\w*|outpac\w*)\b", re.I), 3.0),
        (re.compile(r"\bteammates?\b", re.I), 2.5),
        # "Between X and Y, who beat the other?" / "Who was quicker, A or B?"
        (re.compile(r"\bbetween\s+\w+\s+and\s+\w+\b.*\bwho\b", re.I), 3.4),
        (re.compile(r"\bwho\s+(was|is|were)\b.*\b(quicker|faster|better|ahead)\b.*\b\w+\s+or\s+\w+", re.I), 3.4),
    ],
    "pit_stops_strategy": [
        (re.compile(r"\b(pit[\s\-]?stops?|pit[\s\-]?lane|pit\s+strategy|box\s+stops?)\b", re.I), 3.0),
        (re.compile(r"\b(fastest|quickest|shortest|slowest|average)\b.*\bstops?\b", re.I), 2.5),
    ],
    "qualifying_grid": [
        (re.compile(r"\b(qualif\w*|pole\s+positions?|poles?|q1|q2|q3|front\s+row)\b", re.I), 2.8),
        # "start" is matched as a stem so that "starting slot"/"starting grid" hit.
        (re.compile(r"\b(gained|lost|climb\w*)\b.*\b(places?|positions?)\b.*\b(grid|start)", re.I), 3.0),
        (re.compile(r"\bgrid\s+(vs\.?|versus|to)\s+finish\b", re.I), 3.0),
        (re.compile(r"\bstart(ed|ing)?\s+(from\s+)?(p1|pole|first|front)\b", re.I), 3.0),
        (re.compile(r"\btopped\s+qualifying\b", re.I), 3.0),
    ],
    "retirements_reliability": [
        (re.compile(r"\b(retire\w*|dnf|dnfs|did\s+not\s+finish|crash\w*|collision|engine\s+failure|mechanical|attrition|status)\b", re.I), 2.8),
    ],
    "season_history": [
        # Stems, so changed/switching/moved/transferred all match, and teams or
        # constructors may be named.
        (re.compile(r"\b(chang\w*|switch\w*|mov\w*|transfer\w*)\s+(teams?|constructors?)\b", re.I), 3.2),
        (re.compile(r"\b(championship|standings?|points?\s+leader|won\s+the\s+title|world\s+champion)\b", re.I), 2.6),
        (re.compile(r"\b(finished?\s+first\s+in\s+points|led\s+the\s+championship|top\s+of\s+the\s+standings)\b", re.I), 3.2),
        (re.compile(r"\b(which|what|list|all)\s+(the\s+)?drivers?\s+(who\s+)?(raced?|drove|drive|competed|were)\b", re.I), 2.9),
        (re.compile(r"\bhow\s+many\s+(races?|rounds?|grand\s+prix\s+rounds?)\b.*\b(were|in\s+the|took\s+place)\b", re.I), 2.9),
    ],
    "constructor_performance": [
        (re.compile(r"\b(constructor|team)\b.*\b(points?|wins?|podiums?|reliable|reliability|record|performance)\b", re.I), 2.5),
        (re.compile(r"\b(reliable|reliability|dependable|finish\s+rate)\b", re.I), 2.2),
        (re.compile(TEAM_NAME_RE, re.I), 1.4),
        # A named team together with a performance word outranks the generic
        # "championship"/"how many races" rules that would otherwise win.
        (re.compile(TEAM_NAME_RE + r".{0,40}\b(points?|wins?|won|podiums?|tally|record|scored?)\b", re.I), 3.0),
        (re.compile(r"\b(points?|wins?|won|podiums?|tally)\b.{0,40}" + TEAM_NAME_RE, re.I), 3.0),
    ],
    "race_circuit_facts": [
        (re.compile(r"\b(who\s+won|winner|took\s+victory|podium\s+of|podium\s+at|fastest\s+lap\s+(at|of|in))\b.*\b(grand\s+prix|gp)\b", re.I), 2.9),
        (re.compile(r"\b(where\s+is|location|country|located|altitude|coordinates|city)\b.*\b(circuit|track|gp|grand\s+prix)?\b", re.I), 2.8),
        # "hosted" outranks the generic "championship" rule in season_history.
        (re.compile(r"\b(races?\s+held|hosted|host)\b", re.I), 3.0),
        (re.compile(r"\bhow\s+many\s+races?\b.*\b(at|on|circuit|track)\b", re.I), 2.5),
        (re.compile(r"\b(top\s+(three|3)\s+finishers?|finished\s+(?:in\s+the\s+)?top\s+(?:three|3)|stood\s+on\s+the\s+podium|clocked\s+the\s+fastest\s+lap)\b", re.I), 3.0),
    ],
    "driver_performance": [
        (re.compile(r"\b(wins?|victories|podiums?|points?|average\s+finish|career|results?|scored?)\b", re.I), 1.8),
        # Paraphrases that previously matched nothing and fell to out_of_scope.
        (re.compile(r"\b(rostrum|race\s+summary|season\s+summary)\b", re.I), 2.4),
        (re.compile(r"\b(mean|average|avg)\s+(finishing\s+)?(spot|position|place|finish)\b", re.I), 2.4),
        (re.compile(r"\bstand\s+on\s+the\s+(rostrum|podium)\b", re.I), 2.4),
    ],
}


class RuleBasedIntentClassifier:
    """Deterministic keyword + paraphrase regex classifier."""

    def classify(
        self,
        text: str,
        cached_intent: Optional[str] = None,
        extracted_entities: Optional[Dict[str, Any]] = None,
    ) -> IntentResult:
        if is_implicit_followup(text, cached_intent, extracted_entities=extracted_entities):
            return IntentResult(
                intent=cached_intent,  # type: ignore[arg-type]
                confidence=1.0,
                is_followup=True,
                reason="Implicit follow-up kept cached intent.",
            )

        scores: Dict[str, float] = {intent: 0.0 for intent in ALL_INTENTS}
        for intent, patterns in RULE_PATTERNS.items():
            for regex, weight in patterns:
                if regex.search(text):
                    scores[intent] += weight

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_intent, best_score = ranked[0]
        second_intent, second_score = ranked[1]

        if best_score == 0.0:
            if cached_intent and PRONOUN_FOLLOWUP_RE.search(text):
                return IntentResult(
                    intent=cached_intent,
                    confidence=0.75,
                    is_followup=True,
                    reason="Pronoun follow-up kept cached intent.",
                )
            return IntentResult(
                intent="out_of_scope",
                confidence=0.0,
                second_best_intent=second_intent,
                second_best_score=second_score,
                reason="No F1 intent rule matched.",
            )

        return IntentResult(
            intent=best_intent,
            confidence=min(1.0, best_score / 5.0),
            second_best_intent=second_intent,
            second_best_score=min(1.0, second_score / 5.0),
            reason=f"Rule score={best_score:.2f} vs 2nd={second_score:.2f}.",
        )


# ---------------------------------------------------------------------------
# Approach 2: Neural Embedding Similarity Classifier (with score + margin)
# ---------------------------------------------------------------------------

class EmbeddingIntentClassifier:
    """
    Embeds seed phrasings once and routes queries by max cosine similarity.
    Applies min_score and min_margin thresholds; asks user to rephrase rather
    than guessing when uncertain, and never marks a query OOD by similarity alone.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        min_score: float = 0.30,
        min_margin: float = 0.005,
        top_k: int = 2,
        encoder: Any = None,
    ) -> None:
        # Thresholds are calibrated on the 50-question tuning set rather than
        # guessed.  Every intent here is a family of F1 retrieval questions, so
        # their seed phrasings sit close together in the embedding space and the
        # top-2 cosine margin is naturally small (often < 0.03).  `top_k=2` uses
        # the mean of the top-2 cosine similarities per intent to reduce noise
        # from any single outlier phrasing.
        import numpy as np

        self.model_name = model_name
        self.min_score = min_score
        self.min_margin = min_margin
        self.top_k = max(1, int(top_k))
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(model_name)
        else:
            self.encoder = encoder
        self._rule_ood_guard = RULE_PATTERNS["out_of_scope"]

        # Pre-compute normalized embeddings for every intent's seed phrasings once
        self._intent_embeddings: Dict[str, Any] = {}
        for intent, spec in INTENT_SPECS.items():
            embs = self.encoder.encode(spec.example_phrasings, normalize_embeddings=True)
            self._intent_embeddings[intent] = np.asarray(embs, dtype=np.float32)

    def _has_explicit_ood_signal(self, text: str) -> bool:
        return any(regex.search(text) for regex, _ in self._rule_ood_guard)

    def classify(
        self,
        text: str,
        cached_intent: Optional[str] = None,
        extracted_entities: Optional[Dict[str, Any]] = None,
    ) -> IntentResult:
        import numpy as np

        # 1. Handle follow-ups first so they reuse cached intent
        if is_implicit_followup(text, cached_intent, extracted_entities=extracted_entities):
            return IntentResult(
                intent=cached_intent,  # type: ignore[arg-type]
                confidence=1.0,
                is_followup=True,
                reason="Implicit follow-up kept cached intent.",
            )

        # 2. Explicit out-of-scope check (combined with embedding vote, not similarity alone)
        explicit_ood = self._has_explicit_ood_signal(text)

        q_emb = self.encoder.encode([text], normalize_embeddings=True)[0]
        scores: Dict[str, float] = {}
        for intent, embs in self._intent_embeddings.items():
            # Mean of top-k cosine similarities against seed phrasings of each intent
            sims = [float(x) for x in (embs @ q_emb)]
            k = min(self.top_k, len(sims))
            top_sims = sorted(sims, reverse=True)[:k]
            scores[intent] = sum(top_sims) / k

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_intent, best_score = ranked[0]
        second_intent, second_score = ranked[1]
        margin = best_score - second_score

        # 3. Rule: NEVER mark out-of-scope by embedding similarity alone!
        if best_intent == "out_of_scope":
            if explicit_ood:
                return IntentResult(
                    intent="out_of_scope",
                    confidence=best_score,
                    second_best_intent=second_intent,
                    second_best_score=second_score,
                    reason="Matched explicit out-of-scope guard.",
                )
            # Without an explicit OOD signal, ask the user to rephrase rather than refusing by similarity alone
            return IntentResult(
                intent="uncertain",
                confidence=best_score,
                second_best_intent=second_intent,
                second_best_score=second_score,
                needs_rephrase=True,
                reason="OOD embedding similarity without explicit OOD signal; ask to rephrase.",
            )

        if explicit_ood and best_score < 0.60:
            return IntentResult(
                intent="out_of_scope",
                confidence=1.0 - best_score,
                second_best_intent=best_intent,
                second_best_score=best_score,
                reason="Explicit out-of-scope topic detected.",
            )

        # 4. Apply min_score and min_margin thresholds
        if best_score < self.min_score or margin < self.min_margin:
            # Check if it's a pronoun follow-up with a valid cached intent
            if cached_intent and PRONOUN_FOLLOWUP_RE.search(text):
                return IntentResult(
                    intent=cached_intent,
                    confidence=best_score,
                    second_best_intent=second_intent,
                    second_best_score=second_score,
                    is_followup=True,
                    reason="Pronoun follow-up preserved cached intent.",
                )
            return IntentResult(
                intent=best_intent,
                confidence=best_score,
                second_best_intent=second_intent,
                second_best_score=second_score,
                needs_rephrase=True,
                reason=f"Below threshold (score={best_score:.2f} < {self.min_score} or margin={margin:.2f} < {self.min_margin}).",
            )

        return IntentResult(
            intent=best_intent,
            confidence=best_score,
            second_best_intent=second_intent,
            second_best_score=second_score,
            reason=f"Embedding match (score={best_score:.2f}, margin={margin:.2f}).",
        )


# ---------------------------------------------------------------------------
# Approach 3: Prompted LLM Intent Classifier (Milestone 3 Section 1.a)
# ---------------------------------------------------------------------------

def build_llm_intent_system_prompt() -> str:
    """
    Build the deterministic system prompt listing all 10 exact intent labels
    from INTENT_SPECS, each intent's short description, 4 example phrasings,
    and the explicit 'unsure' fallback token.
    """
    lines: List[str] = [
        "You are an exact Formula 1 intent classifier for a Neo4j Knowledge Graph assistant (1950-2024).",
        "Classify the user's message into EXACTLY ONE of the following 10 intent labels, or return `unsure` if the message is genuinely ambiguous between intents:",
        "",
    ]
    for intent_name in ALL_INTENTS:
        spec = INTENT_SPECS[intent_name]
        lines.append(f"- {spec.name}: {spec.description}")
        examples = " | ".join(f'"{ex}"' for ex in spec.example_phrasings[:4])
        lines.append(f"  Examples: {examples}")
    lines.extend(
        [
            "- unsure: Use ONLY when the user's message is too vague or ambiguous to assign to a single intent above.",
            "",
            "OUTPUT RULES (STRICT):",
            "1. Output ONLY the exact single intent label string from the list above (or `unsure`).",
            "2. Do NOT output punctuation, quotes, markdown, backticks, or any explanation.",
        ]
    )
    return "\n".join(lines)


class LLMIntentClassifier:
    """
    Structured-prompt LLM intent classifier (Milestone 3 Section 1.a).
    Uses a fast Groq LLM at temperature=0.0, max_tokens=32 and enforces the
    strict refusal/rephrase rule: API errors, 'unsure', or any non-exact label
    sets needs_rephrase=True so the assistant asks the user to rephrase.
    """

    def __init__(
        self,
        llm_client: Any = None,
        model_cfg: Any = None,
        model_id: str = "qwen/qwen3.8-27b",
        temperature: float = 0.0,
        max_tokens: int = 32,
    ) -> None:
        from config import ModelConfig, load_settings
        from src.llm.llm_client import LLMClient

        self.llm_client = llm_client if llm_client is not None else LLMClient()
        if model_cfg is not None:
            self.model_cfg = model_cfg
        else:
            settings = load_settings()
            self.model_cfg = settings.models.get(
                model_id,
                ModelConfig(
                    model_id=model_id,
                    display_name=model_id,
                    provider="groq",
                    base_url="https://api.groq.com/openai/v1",
                    api_key_env="GROQ_API_KEY",
                ),
            )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._system_prompt = build_llm_intent_system_prompt()

    def build_messages(self, text: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": f"User message: {text.strip()}\nIntent label:"},
        ]

    def classify(
        self,
        text: str,
        cached_intent: Optional[str] = None,
        extracted_entities: Optional[Dict[str, Any]] = None,
    ) -> IntentResult:
        # 1. Reuse cached intent on implicit follow-ups without burning an API call
        if is_implicit_followup(text, cached_intent, extracted_entities=extracted_entities):
            return IntentResult(
                intent=cached_intent,  # type: ignore[arg-type]
                confidence=1.0,
                is_followup=True,
                reason="Implicit follow-up kept cached intent (no LLM call).",
                latency_ms=0.0,
            )

        messages = self.build_messages(text)
        resp = self.llm_client.generate(
            self.model_cfg,
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # 2. Strict Section 1.a rule: API failure -> ask user to rephrase rather than guessing
        if resp.error_banner or resp.used_fallback:
            return IntentResult(
                intent="uncertain",
                confidence=0.0,
                needs_rephrase=True,
                reason=f"LLM intent API failure ({resp.error_banner or 'fallback'}); ask user to rephrase.",
                latency_ms=resp.latency_ms,
            )

        # 3. Clean whitespace/quotes/backticks and require exact match in VALID_INTENTS
        cleaned = (resp.answer or "").strip().strip("`'\" \t\r\n").lower()
        if cleaned == "unsure" or cleaned not in VALID_INTENTS:
            # The classifier is sent one message, never the conversation, so a pronoun
            # reference has no antecedent it can see: "How many points did he score in
            # 2019?" is genuinely unclassifiable in isolation and the model says so.
            # That sentence is one of the brief's four follow-up examples, though, and it
            # must reuse the cached driver. When the only thing missing is the referent,
            # keep the cached intent rather than asking the user to rephrase; the session
            # cache already resolves "he" to the cached driver.
            if (
                cached_intent
                and cached_intent != "out_of_scope"
                and PRONOUN_FOLLOWUP_RE.search(text)
                and not _has_ood_trigger(text)
            ):
                return IntentResult(
                    intent=cached_intent,
                    confidence=0.75,
                    is_followup=True,
                    reason="LLM was unsure on a pronoun reference; kept cached intent.",
                    latency_ms=resp.latency_ms,
                )
            return IntentResult(
                intent="uncertain",
                confidence=0.0,
                needs_rephrase=True,
                reason=f"LLM returned '{cleaned or '<empty>'}' (unsure/invalid); ask user to rephrase.",
                latency_ms=resp.latency_ms,
            )

        return IntentResult(
            intent=cleaned,
            confidence=1.0,
            needs_rephrase=False,
            reason=f"LLM exact intent match ({self.model_cfg.model_id}, {resp.latency_ms:.0f} ms).",
            latency_ms=resp.latency_ms,
        )
