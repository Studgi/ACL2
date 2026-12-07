# src/nlu/entity_extractor.py
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


def _norm(text: str) -> str:
    """Lowercase, strip accents, and collapse punctuation for robust matching."""
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]", " ", ascii_only.lower()).strip()


def _compact(text: str) -> str:
    return _norm(text).replace(" ", "")


CONSTRUCTOR_ALIASES: Dict[str, str] = {
    "redbull": "Red Bull",
    "red bull racing": "Red Bull",
    "rbr": "Red Bull",
    "mercedes amg": "Mercedes",
    "mercedes benz": "Mercedes",
    "merc": "Mercedes",
    "scuderia ferrari": "Ferrari",
    "aston martin": "Aston Martin",
    "aston": "Aston Martin",
    "alphatauri": "AlphaTauri",
    "alpha tauri": "AlphaTauri",
    "toro rosso": "Toro Rosso",
    "tororosso": "Toro Rosso",
    "alfa romeo": "Alfa Romeo",
    "alfaromeo": "Alfa Romeo",
    "force india": "Force India",
    "forceindia": "Force India",
    "racing point": "Racing Point",
    "haas": "Haas F1 Team",
    "haas f1": "Haas F1 Team",
    "rb": "RB F1 Team",
    "vcarb": "RB F1 Team",
    "kick sauber": "Sauber",
}

CIRCUIT_ALIASES: Dict[str, str] = {
    "silverstone": "Silverstone Circuit",
    "monza": "Autodromo Nazionale di Monza",
    "spa": "Circuit de Spa-Francorchamps",
    "spa francorchamps": "Circuit de Spa-Francorchamps",
    "monaco": "Circuit de Monaco",
    "interlagos": "Autódromo José Carlos Pace",
    "suzuka": "Suzuka Circuit",
    "imola": "Autodromo Enzo e Dino Ferrari",
    "zandvoort": "Circuit Park Zandvoort",
    "red bull ring": "Red Bull Ring",
    "spielberg": "Red Bull Ring",
    "lusail": "Losail International Circuit",
    "losail": "Losail International Circuit",
    "qatar": "Losail International Circuit",
    "bahrain": "Bahrain International Circuit",
    "sakhir": "Bahrain International Circuit",
    "jeddah": "Jeddah Corniche Circuit",
    "miami": "Miami International Autodrome",
    "cota": "Circuit of the Americas",
    "austin": "Circuit of the Americas",
    "yas marina": "Yas Marina Circuit",
    "abu dhabi": "Yas Marina Circuit",
    "melbourne": "Albert Park Grand Prix Circuit",
    "albert park": "Albert Park Grand Prix Circuit",
    "montreal": "Circuit Gilles Villeneuve",
    "baku": "Baku City Circuit",
    "barcelona": "Circuit de Barcelona-Catalunya",
    "catalunya": "Circuit de Barcelona-Catalunya",
    "hungaroring": "Hungaroring",
    "budapest": "Hungaroring",
    "singapore": "Marina Bay Street Circuit",
    "marina bay": "Marina Bay Street Circuit",
    "las vegas": "Las Vegas Strip Street Circuit",
    "vegas": "Las Vegas Strip Street Circuit",
}


@dataclass
class ExtractionResult:
    entities: Dict[str, Any] = field(default_factory=dict)
    ambiguities: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    pre_race_overrides: Dict[str, float] = field(default_factory=dict)  # e.g. grid=4 from chat


class EntityExtractor:
    """Extracts F1 drivers, constructors, circuits, races, and seasons/year ranges."""

    def __init__(self, data_dir: Path) -> None:
        self.drivers = self._load_csv(data_dir / "drivers.csv")
        self.constructors = self._load_csv(data_dir / "constructors.csv")
        self.circuits = self._load_csv(data_dir / "circuits.csv")
        self.races = self._load_csv(data_dir / "races.csv")

        self._build_indexes()

    @staticmethod
    def _load_csv(path: Path) -> List[Dict[str, str]]:
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def _build_indexes(self) -> None:
        # Drivers: full name and surname lookup
        self.driver_by_full: Dict[str, Dict[str, Any]] = {}
        self.drivers_by_surname: Dict[str, List[Dict[str, Any]]] = {}
        for d in self.drivers:
            rec = {
                "driverId": int(d["driverId"]),
                "full_name": f"{d['forename']} {d['surname']}".strip(),
                "forename": d["forename"].strip(),
                "surname": d["surname"].strip(),
                "code": d.get("code", ""),
            }
            self.driver_by_full[_norm(rec["full_name"])] = rec
            skey = _norm(rec["surname"])
            self.drivers_by_surname.setdefault(skey, []).append(rec)

        # Constructors: name + compact form
        self.constructor_by_name: Dict[str, Dict[str, Any]] = {}
        self.constructor_by_compact: Dict[str, Dict[str, Any]] = {}
        for c in self.constructors:
            rec = {
                "constructorId": int(c["constructorId"]),
                "constructor_name": c["name"].strip(),
            }
            self.constructor_by_name[_norm(rec["constructor_name"])] = rec
            self.constructor_by_compact[_compact(rec["constructor_name"])] = rec

        # Circuits: name, location (city), country
        self.circuit_by_name: Dict[str, Dict[str, Any]] = {}
        self.circuits_by_loc: Dict[str, List[Dict[str, Any]]] = {}
        for ci in self.circuits:
            rec = {
                "circuitId": int(ci["circuitId"]),
                "circuit_name": ci["name"].strip(),
                "circuit_loc": ci["location"].strip(),
                "circuit_country": ci["country"].strip(),
            }
            self.circuit_by_name[_norm(rec["circuit_name"])] = rec
            self.circuits_by_loc.setdefault(_norm(rec["circuit_loc"]), []).append(rec)

        # Unique Grand Prix names
        self.gp_names: Dict[str, str] = {}
        for r in self.races:
            name = r["name"].strip()
            self.gp_names[_norm(name)] = name
            if name.lower().endswith(" grand prix"):
                short = _norm(name[: -len(" grand prix")]) + " gp"
                self.gp_names[short] = name

    def extract(self, text: str) -> ExtractionResult:
        res = ExtractionResult()
        norm_text = f" {_norm(text)} "
        compact_text = _compact(text)

        # 1. Seasons & year ranges
        self._extract_years(text, res)

        # 2. Drivers (full name first, then unambiguous surnames; flag ambiguous surnames)
        self._extract_drivers(norm_text, res)

        # 3. Races (Grand Prix name + optional year)
        self._extract_race(norm_text, res)

        # 4. Circuits (aliases, full circuit name, or city/location) — run BEFORE constructors
        #    so circuit names like "Red Bull Ring" never trigger constructor "Red Bull".
        self._extract_circuit(norm_text, res)

        # 5. Constructors (aliases + canonical names, masking circuit phrase "red bull ring")
        ctor_norm = re.sub(r"\bred\s+bull\s+ring\b", " ", norm_text)
        ctor_compact = ctor_norm.replace(" ", "")
        self._extract_constructor(ctor_norm, ctor_compact, res)

        # 6. Pre-race numeric hints for chat-triggered podium prediction (e.g., "grid 4", "P2")
        self._extract_prerace_hints(text, res)

        return res

    def _extract_years(self, text: str, res: ExtractionResult) -> None:
        m_between = re.search(
            r"\b(?:between|from)\s+(19[5-9]\d|20[0-2]\d)\s+(?:and|to|\-)\s+(19[5-9]\d|20[0-2]\d)\b",
            text,
            re.I,
        )
        if m_between:
            y1, y2 = sorted([int(m_between.group(1)), int(m_between.group(2))])
            res.entities["start_year"] = y1
            res.entities["end_year"] = y2
            return

        m_before = re.search(r"\b(?:before|prior\s+to|until)\s+(19[5-9]\d|20[0-2]\d)\b", text, re.I)
        if m_before:
            res.entities["start_year"] = 1950
            res.entities["end_year"] = int(m_before.group(1)) - 1
            res.entities["year_qualifier"] = f"before {m_before.group(1)}"
            return

        m_after = re.search(r"\b(?:after|since)\s+(19[5-9]\d|20[0-2]\d)\b", text, re.I)
        if m_after:
            y = int(m_after.group(1))
            res.entities["start_year"] = y + 1 if "after" in m_after.group(0).lower() else y
            res.entities["end_year"] = 2024
            return

        m_decade = re.search(r"\b(19[5-9]0|20[0-2]0)s\b", text, re.I)
        if m_decade:
            decade_start = int(m_decade.group(1))
            res.entities["start_year"] = decade_start
            res.entities["end_year"] = decade_start + 9
            return

        years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", text)]
        if len(years) >= 2:
            res.entities["start_year"] = min(years)
            res.entities["end_year"] = max(years)
        elif len(years) == 1:
            res.entities["season"] = years[0]

    def _extract_drivers(self, norm_text: str, res: ExtractionResult) -> None:
        found: List[tuple[int, Dict[str, Any]]] = []
        matched_spans: List[str] = []

        # Pass A: Full names (longest first)
        for full_key in sorted(self.driver_by_full.keys(), key=len, reverse=True):
            needle = f" {full_key} "
            pos = norm_text.find(needle)
            if pos != -1:
                found.append((pos, self.driver_by_full[full_key]))
                matched_spans.append(full_key)

        # Pass B: Surnames (skip common English words & already-matched full names)
        stop_surnames = {
            "race", "grid", "wing", "park", "hall", "bell", "hill", "king", "young",
            "long", "white", "black", "brown", "green", "miles", "cross", "speed",
            "short", "smart", "sharp", "power", "pole", "stop", "stops", "start",
            "round", "season", "wins", "points", "time", "fast", "best", "most",
            "who", "how", "what", "when", "where", "which", "team", "cars", "lead",
            # Real driver surnames that are far more often ordinary words in a
            # question than a reference to that driver.  "driver" is the critical
            # one: Paddy Driver (id 310) otherwise matches almost every question.
            "driver", "drivers", "said", "love", "rose", "ward", "marsh",
        }
        # Keep notable ambiguous F1 surnames explicit even if short
        explicit_check_surnames = {"hill", "schumacher", "verstappen", "rosberg", "sainz", "villeneuve", "piquet", "magnussen", "fittipaldi", "senna"}

        ambiguous_hits: List[tuple[int, List[Dict[str, Any]]]] = []
        for skey, candidates in self.drivers_by_surname.items():
            if len(skey) < 4 and skey not in explicit_check_surnames:
                continue
            if skey in stop_surnames and skey not in explicit_check_surnames:
                continue
            if any(skey in span.split() for span in matched_spans):
                continue
            needle = f" {skey} "
            pos = norm_text.find(needle)
            if pos != -1:
                if len(candidates) == 1:
                    found.append((pos, candidates[0]))
                else:
                    # Ambiguous surname -> preserve position & do not overwrite earlier hits
                    ambiguous_hits.append((pos, candidates))

        found.sort(key=lambda x: x[0])
        ambiguous_hits.sort(key=lambda x: x[0])

        if len(found) >= 1:
            res.entities["driver"] = found[0][1]
        if len(found) >= 2:
            res.entities["driver2"] = found[1][1]

        # Assign ambiguous hits to the first open driver slot without overwriting existing entities/ambiguities
        for _, cands in ambiguous_hits:
            if "driver" not in res.entities and "driver" not in res.ambiguities:
                res.ambiguities["driver"] = cands
            elif "driver2" not in res.entities and "driver2" not in res.ambiguities:
                res.ambiguities["driver2"] = cands

    def _extract_constructor(self, norm_text: str, compact_text: str, res: ExtractionResult) -> None:
        # Pass A: Compact & common aliases
        for alias, canonical in sorted(CONSTRUCTOR_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
            if f" {alias} " in norm_text or (len(alias) >= 6 and alias.replace(" ", "") in compact_text):
                rec = self.constructor_by_name.get(_norm(canonical))
                if rec:
                    res.entities["constructor"] = rec
                    return

        # Pass B: Canonical constructor names (longest first, avoid tiny collisions)
        for cname in sorted(self.constructor_by_name.keys(), key=len, reverse=True):
            if len(cname) < 4:
                continue
            if f" {cname} " in norm_text:
                res.entities["constructor"] = self.constructor_by_name[cname]
                return

    def _extract_race(self, norm_text: str, res: ExtractionResult) -> None:
        for gp_key in sorted(self.gp_names.keys(), key=len, reverse=True):
            if f" {gp_key} " in norm_text:
                res.entities["race_name"] = self.gp_names[gp_key]
                return

    def _extract_circuit(self, norm_text: str, res: ExtractionResult) -> None:
        for alias, canonical in sorted(CIRCUIT_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
            if f" {alias} " in norm_text:
                rec = self.circuit_by_name.get(_norm(canonical))
                if rec:
                    res.entities["circuit"] = rec
                    return

        for cname in sorted(self.circuit_by_name.keys(), key=len, reverse=True):
            if f" {cname} " in norm_text:
                res.entities["circuit"] = self.circuit_by_name[cname]
                return

        for loc, candidates in self.circuits_by_loc.items():
            if len(loc) < 4:
                continue
            if f" {loc} " in norm_text:
                if len(candidates) == 1:
                    res.entities["circuit"] = candidates[0]
                else:
                    res.ambiguities["circuit"] = candidates
                return

    def _extract_prerace_hints(self, text: str, res: ExtractionResult) -> None:
        if re.search(r"\b(on\s+pole|pole\s+position)\b", text, re.I):
            res.pre_race_overrides["grid"] = 1
            res.pre_race_overrides["quali_pos"] = 1
        m_grid = re.search(r"\b(?:grid|starting|starts?|p)\s*#?(\d{1,2})\b", text, re.I)
        if m_grid:
            val = int(m_grid.group(1))
            if 1 <= val <= 24:
                res.pre_race_overrides["grid"] = val