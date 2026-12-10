# src/pipeline/session_manager.py
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.nlu.entity_extractor import ExtractionResult
from src.nlu.intents import INTENT_SPECS

PRONOUN_REF_RE = re.compile(r"\b(he|his|him|they|their|them|there)\b", re.I)

# Words people wrap a disambiguation answer in. They carry no identifying information,
# so they are stripped before the reply is matched against the candidate names.
_CLARIFY_FILLER_WORDS = {
    "i", "im", "we", "you", "it", "its", "the", "a", "an", "of", "to", "for",
    "mean", "meant", "meaning", "means", "think", "thought", "want", "wanted",
    "talking", "talk", "about", "refer", "referring", "asking", "ask", "said",
    "please", "thanks", "thank", "yes", "yeah", "yep", "no", "nope", "ok", "okay",
    "one", "option", "choice", "pick", "choose", "select", "that", "this", "was",
    "is", "am", "are", "be", "my", "me", "sorry", "actually", "just", "lets",
}

# A reply may also select by position: "1", "the first one", "second".
_ORDINAL_WORDS = {
    "1": 0, "first": 0, "1st": 0,
    "2": 1, "second": 1, "2nd": 1,
    "3": 2, "third": 2, "3rd": 2,
    "4": 3, "fourth": 3, "4th": 3,
    "5": 4, "fifth": 4, "5th": 4,
}


@dataclass
class SessionCache:
    last_intent: Optional[str] = None
    entities: Dict[str, Any] = field(default_factory=dict)
    pending_clarification: Optional[Dict[str, Any]] = None

    def update_from_turn(
        self,
        intent: str,
        extraction: ExtractionResult,
        is_followup: bool,
        user_text: str = "",
    ) -> Dict[str, Any]:
        """
        Merge newly extracted entities into the session cache.
        - Out-of-scope questions do NOT clear or modify the cache.
        - Follow-ups (or turns containing pronouns like he/his/they/there) reuse the
          prior cache and overwrite only newly supplied slots (clearing conflicting
          temporal or location slots).
        - New standalone questions start fresh from extraction.entities so unrelated
          prior filters (e.g., circuit=Silverstone) do not poison the new query;
          only a missing *required* slot is inherited from prior cache if needed.
        """
        if intent == "out_of_scope":
            return dict(self.entities)

        prior_entities = dict(self.entities)
        self.last_intent = intent

        has_pronoun = bool(user_text and PRONOUN_REF_RE.search(user_text))
        reuse_prior = is_followup or has_pronoun

        if reuse_prior:
            merged = dict(prior_entities)
            # Clear conflicting temporal/location slots when replaced
            if "season" in extraction.entities:
                merged.pop("start_year", None)
                merged.pop("end_year", None)
                merged.pop("year_qualifier", None)
            elif "start_year" in extraction.entities:
                merged.pop("season", None)
                if "year_qualifier" not in extraction.entities:
                    merged.pop("year_qualifier", None)

            if "race_name" in extraction.entities and "circuit" not in extraction.entities:
                merged.pop("circuit", None)
            elif "circuit" in extraction.entities and "race_name" not in extraction.entities:
                merged.pop("race_name", None)

            for slot, val in extraction.entities.items():
                merged[slot] = val
        else:
            # Standalone turn: start strictly from newly extracted entities
            merged = dict(extraction.entities)

            # Only inherit a missing *required* slot from prior cache if the new turn
            # would otherwise be missing its required entity group.
            if prior_entities and self.check_missing_entities(intent, merged) is not None:
                spec = INTENT_SPECS.get(intent)
                if spec:
                    for group in spec.required_entity_groups:
                        missing_keys: List[str] = []
                        can_satisfy = True
                        for slot in group:
                            if slot == "race":
                                if "race_name" not in merged:
                                    if "race_name" in prior_entities:
                                        missing_keys.append("race_name")
                                    else:
                                        can_satisfy = False
                            elif slot == "year_range":
                                if not ("start_year" in merged and "end_year" in merged):
                                    if "start_year" in prior_entities and "end_year" in prior_entities:
                                        missing_keys.extend(["start_year", "end_year"])
                                    else:
                                        can_satisfy = False
                            else:
                                if slot not in merged:
                                    if slot in prior_entities:
                                        missing_keys.append(slot)
                                    else:
                                        can_satisfy = False
                        if can_satisfy and missing_keys:
                            for k in missing_keys:
                                merged[k] = prior_entities[k]
                            break

        self.entities = merged
        return dict(self.entities)

    def set_pending_ambiguity(
        self,
        slot: str,
        candidates: List[Dict[str, Any]],
        intent: str,
        original_question: str,
        extraction: ExtractionResult,
        is_followup: bool = False,
    ) -> None:
        """Store full turn context while awaiting user disambiguation."""
        remaining = {k: v for k, v in extraction.ambiguities.items() if k != slot}
        self.pending_clarification = {
            "type": "ambiguity",
            "slot": slot,
            "candidates": candidates,
            "intent": intent,
            "original_question": original_question,
            "extracted_entities": dict(extraction.entities),
            "pre_race_overrides": dict(extraction.pre_race_overrides),
            "is_followup": is_followup,
            "remaining_ambiguities": remaining,
        }

    def try_resolve_clarification(self, user_reply: str) -> Optional[Dict[str, Any]]:
        """
        If awaiting disambiguation (e.g. 'Michael' for 'Schumacher'), resolve it while
        preserving extracted entities (e.g. season=2004) and pre-race overrides.
        If the user abandons the clarification with an unrelated message, clear
        pending_clarification and return None so normal turn processing proceeds.
        """
        if not self.pending_clarification:
            return None
        pending = self.pending_clarification
        if pending["type"] == "ambiguity":
            reply_low = user_reply.strip().lower()
            # A natural reply is rarely the bare name: "I mean Lewis Hamilton", "the first
            # one", "Lewis please". Matching required EVERY token to appear in the
            # candidate label, so one filler word ("mean") discarded the whole answer and
            # the question was then reclassified into a "please rephrase" reply.
            # Single digits are kept so a bare "1" or "2" can select by position.
            raw_tokens = [
                t for t in re.findall(r"[a-z0-9]+", reply_low) if len(t) >= 2 or t.isdigit()
            ]
            reply_tokens = [t for t in raw_tokens if t not in _CLARIFY_FILLER_WORDS]
            matched_cand: Optional[Dict[str, Any]] = None

            # "1" / "2" / "the first one" / "the second" select by position.
            ordinal = None
            for token in raw_tokens:
                if token in _ORDINAL_WORDS:
                    ordinal = _ORDINAL_WORDS[token]
                    break
            if ordinal is not None and 0 <= ordinal < len(pending["candidates"]):
                matched_cand = pending["candidates"][ordinal]

            if matched_cand is None and reply_tokens:
                for cand in pending["candidates"]:
                    label = (cand.get("full_name") or cand.get("circuit_name", "")).lower()
                    if reply_low in label:
                        matched_cand = cand
                        break
                    # Every meaningful token must appear in the label, so "Lewis Hamilton"
                    # and a bare "Lewis" both resolve while "Michael" matches neither.
                    if all(re.search(rf"\b{re.escape(tok)}\b", label) for tok in reply_tokens):
                        matched_cand = cand
                        break

            if matched_cand is not None:
                extracted_entities = dict(pending.get("extracted_entities", {}))
                extracted_entities[pending["slot"]] = matched_cand
                pre_race_overrides = dict(pending.get("pre_race_overrides", {}))
                remaining = dict(pending.get("remaining_ambiguities", {}))

                # If a second slot was also ambiguous (e.g. "Compare Schumacher and Verstappen"),
                # advance to the next ambiguity while retaining the first resolved slot.
                if remaining:
                    next_slot, next_cands = next(iter(remaining.items()))
                    self.pending_clarification = {
                        **pending,
                        "slot": next_slot,
                        "candidates": next_cands,
                        "extracted_entities": extracted_entities,
                        "remaining_ambiguities": {k: v for k, v in remaining.items() if k != next_slot},
                    }
                    return {
                        "resolved": False,
                        "needs_more_clarification": True,
                        "slot": next_slot,
                        "candidates": next_cands,
                        "intent": pending["intent"],
                        "question": pending["original_question"],
                    }

                resolved_ext = ExtractionResult(
                    entities=extracted_entities,
                    ambiguities={},
                    pre_race_overrides=pre_race_overrides,
                )
                active_entities = self.update_from_turn(
                    pending["intent"],
                    resolved_ext,
                    is_followup=bool(pending.get("is_followup", False)),
                    user_text=pending["original_question"],
                )
                self.pending_clarification = None
                return {
                    "resolved": True,
                    "intent": pending["intent"],
                    "question": pending["original_question"],
                    "entities": active_entities,
                    "pre_race_overrides": pre_race_overrides,
                }

        # User abandoned clarification with an unrelated reply/question -> clear pending state
        self.pending_clarification = None
        return None

    @staticmethod
    def check_compound_question(user_text: str) -> Optional[str]:
        """Return a clarification when one message contains two separate questions.

        The pipeline answers one question per turn: a single intent selects a single
        template. A message like "Who won the 2019 German GP? then Where is Spa?"
        extracts entities from BOTH halves, so the template filters on a race name from
        one and a circuit from the other and can never match. The honest failure is to
        say the message holds two questions, not to report that the graph has no data --
        it answers both perfectly when they are asked separately.
        """
        if not user_text:
            return None
        text = user_text.strip()
        # A question mark with substantive text after it means a second question follows.
        parts = [p.strip() for p in re.split(r"\?+", text) if p.strip()]
        if len(parts) < 2 or not text.rstrip().endswith("?"):
            # Also catch "... ? then ..." where the trailing mark is missing.
            if not re.search(r"\?\s*\S", text):
                return None
        substantive = [p for p in parts if len(p.split()) >= 3]
        if len(substantive) < 2:
            return None
        first, second = substantive[0], substantive[1]
        second = re.sub(r"^(then|and then|also|and also|next|after that)\b[,\s]*", "", second, flags=re.I)
        return (
            "That message holds two questions, and I answer one per turn so each gets its "
            "own retrieval and its own traceable Cypher query. Could you send them "
            f"separately? Starting with: \"{first.strip()}?\" — then ask \"{second.strip()}?\""
        )

    def check_dangling_time_reference(self, user_text: str) -> Optional[str]:
        """Return a clarification prompt for a temporal word with no year attached.

        "What about after?" names a new time window but no year, so entity extraction
        returns nothing and the cached window survives untouched -- the assistant then
        silently re-answers the previous question on the previous years. The brief's rule
        is to ask rather than guess, so the user is asked which year is meant, with the
        boundary of the cached window offered as the likely answer.
        """
        if not user_text:
            return None
        text = user_text.strip().lower()
        if re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", text):
            return None  # a year is present, nothing dangling
        match = re.search(r"\b(after|before|since|until|prior\s+to|earlier|later)\b", text)
        if not match:
            return None

        word = match.group(1)
        hint = ""
        start, end = self.entities.get("start_year"), self.entities.get("end_year")
        if word in {"after", "since", "later"} and isinstance(end, int):
            hint = f" For example, \"after {end}\"."
        elif word in {"before", "until", "prior to", "earlier"} and isinstance(start, int):
            # 1950 is the dataset floor rather than a boundary the user chose, so
            # suggesting "before 1950" would be useless.
            if start > 1950:
                hint = f" For example, \"before {start}\"."
        return (
            f"Which year do you mean by \"{word}\"? I need a year to set the window, "
            f"and I do not want to answer on the previous one.{hint}"
        )

    def check_missing_entities(self, intent: str, active_entities: Dict[str, Any]) -> Optional[str]:
        """Return a clarification prompt if required entities for the intent are missing."""
        spec = INTENT_SPECS.get(intent)
        if not spec or not spec.required_entity_groups:
            return None

        for group in spec.required_entity_groups:
            if all(
                (slot == "race" and "race_name" in active_entities)
                or (slot == "year_range" and "start_year" in active_entities and "end_year" in active_entities)
                or (slot in active_entities)
                for slot in group
            ):
                return None

        options = " or ".join(" + ".join(g) for g in spec.required_entity_groups)
        return f"Could you specify which {options} you are asking about?"

    def display_dict(self) -> Dict[str, str]:
        """Human-readable cache view for the Streamlit sidebar/header."""
        out: Dict[str, str] = {"Intent": self.last_intent or "—"}
        if "driver" in self.entities:
            out["Driver"] = self.entities["driver"]["full_name"]
        if "driver2" in self.entities:
            out["Driver 2"] = self.entities["driver2"]["full_name"]
        if "constructor" in self.entities:
            out["Constructor"] = self.entities["constructor"]["constructor_name"]
        if "circuit" in self.entities:
            out["Circuit"] = self.entities["circuit"]["circuit_name"]
        if "race_name" in self.entities:
            out["Race"] = self.entities["race_name"]
        if "season" in self.entities:
            out["Season"] = str(self.entities["season"])
        elif "start_year" in self.entities and "end_year" in self.entities:
            out["Years"] = f"{self.entities['start_year']}–{self.entities['end_year']}"
        return out
