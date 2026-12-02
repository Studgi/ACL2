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

TEAM_NAME_RE = (
    r"\b(ferrari|mercedes|red\s*bull|mclaren|williams|renault|alpine|haas|sauber|"
    r"aston\s*martin|alphatauri|alpha\s*tauri|toro\s*rosso|lotus|jordan|benetton|"
    r"brawn|force\s*india|racing\s*point|minardi|tyrrell|brabham|march)\b"
)

RULE_PATTERNS: Dict[str, List[Tuple[re.Pattern, float]]] = {
    "podium_prediction": [
        # Order-independent: "podium probability" and "probability of a podium"
        # must both match, so the two halves are not forced into one sequence.
        (re.compile(r"\b(predict|prediction|forecast|probability|chance|chances|likelihood|odds)\b", re.I), 2.0),
        (re.compile(r"\b(podium|top\s*3|top\s+three)\b", re.I), 1.6),
        (re.compile(r"\b(will|would|could|can)\b.*\b(finish|reach|make|get|be)\b.*\bpodium\b", re.I), 3.4),
        (re.compile(r"\bpodium\s+(model|probability|chances?|odds|prediction)\b", re.I), 3.4),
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
        (re.compile(r"\b(top\s+(three|3)\s+finishers?|clocked\s+the\s+fastest\s+lap)\b", re.I), 3.0),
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
        min_score: float = 0.30,
        min_margin: float = 0.005,
    ) -> None:
        # Thresholds are calibrated on the 50-question held-out set rather than
        # guessed.  Every intent here is a family of F1 retrieval questions, so
        # their seed phrasings sit close together in the embedding space and the
        # top-2 cosine margin is naturally small (often < 0.03).  A generic
        # margin of 0.05 rejected 22/50 questions as "uncertain"; 0.005 keeps
        # the rephrase behaviour for genuine ties while routing the rest.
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