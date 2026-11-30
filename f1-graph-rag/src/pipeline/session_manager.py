# src/pipeline/session_manager.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.nlu.entity_extractor import ExtractionResult
from src.nlu.intents import INTENT_SPECS


@dataclass
class SessionCache:
    last_intent: Optional[str] = None
    entities: Dict[str, Any] = field(default_factory=dict)
    pending_clarification: Optional[Dict[str, Any]] = None  # {"type": "ambiguity"|"missing", "slot": ..., "candidates": ..., "intent": ..., "question": ...}

    def update_from_turn(self, intent: str, extraction: ExtractionResult, is_followup: bool) -> Dict[str, Any]:
        """
        Merge newly extracted entities into the session cache.
        - Out-of-scope questions do NOT clear the cache.
        - Follow-ups reuse the cache and overwrite only newly supplied slots.
        """
        if intent == "out_of_scope":
            return dict(self.entities)

        self.last_intent = intent
        merged = dict(self.entities) if is_followup else dict(self.entities)

        # If a new single season is named, clear stale year range (and vice versa)
        if "season" in extraction.entities:
            merged.pop("start_year", None)
            merged.pop("end_year", None)
        elif "start_year" in extraction.entities:
            merged.pop("season", None)

        # Replace only the slots mentioned in this turn
        for slot, val in extraction.entities.items():
            merged[slot] = val

        self.entities = merged
        return dict(self.entities)

    def try_resolve_clarification(self, user_reply: str) -> Optional[Dict[str, Any]]:
        """If awaiting disambiguation (e.g. 'Michael' for 'Schumacher'), resolve it."""
        if not self.pending_clarification:
            return None
        pending = self.pending_clarification
        if pending["type"] == "ambiguity":
            reply_low = user_reply.strip().lower()
            for cand in pending["candidates"]:
                label = cand.get("full_name") or cand.get("circuit_name", "")
                if reply_low in label.lower():
                    self.entities[pending["slot"]] = cand
                    self.pending_clarification = None
                    return {
                        "resolved": True,
                        "intent": pending["intent"],
                        "question": pending["original_question"],
                        "entities": dict(self.entities),
                    }
        return None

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