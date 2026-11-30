# src/nlu/intent_classifiers.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from src.nlu.intents import ALL_INTENTS, INTENT_SPECS


@dataclass
class IntentResult:
    intent: str
    confidence: float
    second_best_intent: Optional[str] = None
    second_best_score: float = 0.0
    needs_rephrase: bool = False
    is_followup: bool = False
    reason: str = ""


# Short follow-up patterns that carry no new intent of their own
FOLLOWUP_PATTERNS = [
    re.compile(r"^(and\s+)?(what\s+about|how\s+about)\b", re.I),
    re.compile(r"^(and\s+)?(in\s+)?(19[5-9]\d|20[0-2]\d)\s*\??$", re.I),
    re.compile(r"^(and\s+)?(at|for)\s+[\w\s\-]+\??$", re.I),
    re.compile(r"^(same|now)\s+(for|at|in)\b", re.I),
    re.compile(r"^what\s+if\b", re.I),
]

PRONOUN_FOLLOWUP_RE = re.compile(r"\b(he|his|him|they|their|them|there)\b", re.I)


def is_implicit_followup(text: str, cached_intent: Optional[str]) -> bool:
    """Detect follow-ups that reuse the cached intent instead of naming a new one."""
    if not cached_intent or cached_intent == "out_of_scope":
        return False
    cleaned = text.strip()
    if any(p.search(cleaned) for p in FOLLOWUP_PATTERNS):
        return True
    # Very short entity-only reply like "Norris?" or "Monaco 2021?"
    words = cleaned.rstrip("?!.").split()
    if len(words) <= 3 and not re.search(
        r"\b(predict|weather|salary|football|recipe|cook|movie|stock)\b", cleaned, re.I
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# Approach 1: Rule-Based Intent Classifier (keywords + paraphrase patterns)
# ---------------------------------------------------------------------------

RULE_PATTERNS: Dict[str, List[Tuple[re.Pattern, float]]] = {
    "podium_prediction": [
        (re.compile(r"\b(predict|prediction|forecast|probability|chance|chances|likelihood|odds)\b.*\b(podium|top\s*3|finish)\b", re.I), 3.0),
        (re.compile(r"\b(will|could|can)\b.*\b(finish\s+on\s+the\s+podium|make\s+the\s+podium|get\s+a\s+podium)\b", re.I), 3.0),
        (re.compile(r"^\s*predict\b", re.I), 2.5),
    ],
    "out_of_scope": [
        (re.compile(r"\b(salary|net\s+worth|contract|wife|girlfriend|married|gossip|instagram|height|weight)\b", re.I), 3.0),
        (re.compile(r"\b(weather|rain|temperature|tyre|tire|compound|softs?|mediums?|hards?|safety\s+car|drs|overtakes?)\b", re.I), 3.0),
        (re.compile(r"\b(football|soccer|basketball|nba|fifa|world\s+cup|cricket|recipe|cook|python\s+code|movie|bitcoin)\b", re.I), 3.5),
    ],
    "head_to_head": [
        (re.compile(r"\b(head[\s\-]to[\s\-]head|h2h|versus|vs\.?|compare|comparison)\b", re.I), 3.0),
        (re.compile(r"\b(finished?\s+ahead|beat|outperform\w*|outqualif\w*)\b.*\b(more\s+often|or|and)\b", re.I), 3.0),
        (re.compile(r"\bteammates?\b.*\b(better|more|ahead|between)\b", re.I), 2.5),
    ],
    "pit_stops_strategy": [
        (re.compile(r"\b(pit[\s\-]?stops?|pit[\s\-]?lane|pit\s+strategy|box\s+stops?)\b", re.I), 3.0),
        (re.compile(r"\b(fastest|quickest|shortest|slowest|average)\b.*\bstops?\b", re.I), 2.5),
    ],
    "qualifying_grid": [
        (re.compile(r"\b(qualif\w*|pole\s+positions?|poles?|q1|q2|q3|front\s+row)\b", re.I), 2.8),
        (re.compile(r"\b(gained|lost|climb\w*)\b.*\b(places?|positions?)\b.*\b(grid|start)\b", re.I), 3.0),
        (re.compile(r"\bgrid\s+(vs\.?|versus|to)\s+finish\b", re.I), 3.0),
    ],
    "retirements_reliability": [
        (re.compile(r"\b(retire\w*|dnf|dnfs|did\s+not\s+finish|crash\w*|collision|engine\s+failure|mechanical|attrition|status)\b", re.I), 2.8),
    ],
    "season_history": [
        (re.compile(r"\b(changed?\s+teams?|switched?\s+teams?|moved?\s+teams?|transfers?)\b", re.I), 3.0),
        (re.compile(r"\b(championship|standings?|points?\s+leader|won\s+the\s+title|world\s+champion)\b", re.I), 2.6),
        (re.compile(r"\b(which|what|list|all)\s+drivers?\s+(raced?|drove|competed)\b", re.I), 2.6),
        (re.compile(r"\bhow\s+many\s+races?\s+(were|in\s+the)\b", re.I), 2.6),
    ],
    "constructor_performance": [
        (re.compile(r"\b(constructor|team)\b.*\b(points?|wins?|podiums?|reliable|reliability|record|performance)\b", re.I), 2.5),
        (re.compile(r"\b(reliable|reliability)\b", re.I), 2.2),
        (re.compile(r"\b(ferrari|mercedes|red\s*bull|mclaren|williams|renault|alpine|haas|sauber|aston\s*martin|alphatauri|toro\s*rosso|lotus|jordan|benetton|brawn)\b", re.I), 1.4),
    ],
    "race_circuit_facts": [
        (re.compile(r"\b(who\s+won|winner|podium\s+of|podium\s+at|fastest\s+lap\s+at)\b.*\b(grand\s+prix|gp)\b", re.I), 2.8),
        (re.compile(r"\b(where\s+is|location|country|located|altitude|coordinates)\b.*\b(circuit|track|gp|grand\s+prix)?\b", re.I), 2.8),
        (re.compile(r"\b(how\s+many\s+races?|races?\s+held|hosted)\b.*\b(at|on|circuit|track)?\b", re.I), 2.5),
    ],
    "driver_performance": [
        (re.compile(r"\b(wins?|victories|podiums?|points?|average\s+finish|career|results?|scored?)\b", re.I), 1.8),
    ],
}


class RuleBasedIntentClassifier:
    """Deterministic keyword + paraphrase regex classifier."""

    def classify(self, text: str, cached_intent: Optional[str] = None) -> IntentResult:
        if is_implicit_followup(text, cached_intent):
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
        min_score: float = 0.45,
        min_margin: float = 0.05,
    ) -> None:
        self.model_name = model_name
        self.min_score = min_score
        self.min_margin = min_margin
        self.encoder = SentenceTransformer(model_name)
        self._rule_ood_guard = RULE_PATTERNS["out_of_scope"]

        # Pre-compute normalized embeddings for every intent's seed phrasings once
        self._intent_embeddings: Dict[str, np.ndarray] = {}
        for intent, spec in INTENT_SPECS.items():
            embs = self.encoder.encode(spec.example_phrasings, normalize_embeddings=True)
            self._intent_embeddings[intent] = np.asarray(embs, dtype=np.float32)

    def _has_explicit_ood_signal(self, text: str) -> bool:
        return any(regex.search(text) for regex, _ in self._rule_ood_guard)

    def classify(self, text: str, cached_intent: Optional[str] = None) -> IntentResult:
        # 1. Handle follow-ups first so they reuse cached intent
        if is_implicit_followup(text, cached_intent):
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
            # Top-1 cosine similarity against seed phrasings of each intent
            scores[intent] = float(np.max(embs @ q_emb))

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_intent, best_score = ranked[0]
        second_intent, second_score = ranked[1]
        margin = best_score - second_score

        # 3. Rule: Do NOT mark out-of-scope by similarity alone!
        if best_intent == "out_of_scope":
            if explicit_ood or best_score >= 0.62:
                return IntentResult(
                    intent="out_of_scope",
                    confidence=best_score,
                    second_best_intent=second_intent,
                    second_best_score=second_score,
                    reason="Matched out-of-scope examples/guard.",
                )
            # Otherwise ask the user to rephrase instead of silently refusing
            return IntentResult(
                intent="uncertain",
                confidence=best_score,
                second_best_intent=second_intent,
                second_best_score=second_score,
                needs_rephrase=True,
                reason="Low-confidence OOD similarity without explicit OOD signal; ask to rephrase.",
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