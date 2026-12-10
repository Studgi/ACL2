# src/prediction/feature_builder.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

COHORT_START = 1950
HISTORY_WINDOW = 5
TRAIN_END = 2015
VALIDATION_END = 2021
IMPLAUSIBLE_GAP = 100.0
KNOCKOUT_FROM = 2006

FEATURE_GROUPS: Dict[str, List[str]] = {
    "grid": ["grid_position", "grid_missing"],
    "qualifying": [
        "qualifying_position",
        "q1_gap_percent",
        "q1_gap_observed",
        "reached_q2",
        "reached_q3",
        "qualifying_missing",
    ],
    "form": [
        "driver_form_podium_rate",
        "driver_form_mean_finish",
        "driver_form_quali_gap",
        "driver_career_starts",
        "constructor_form_podium_rate",
        "constructor_form_mechanical_rate",
    ],
    "standings": [
        "driver_standing_rank",
        "driver_standing_points",
        "driver_standing_missing",
        "constructor_standing_rank",
        "constructor_standing_points",
        "constructor_standing_missing",
    ],
    "context": ["round", "field_size", "driver_age_years", "is_home"],
}

FEATURES: List[str] = [f for grp in FEATURE_GROUPS.values() for f in grp]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    dtype: str              # "int" | "float" | "bool"
    min_val: float
    max_val: float
    unit: str
    help_text: str


# Data-justified ranges from the 1950-2024 Ergast cohort (Section 4.a.2)
FEATURE_SPECS: Dict[str, FeatureSpec] = {
    "grid_position": FeatureSpec("grid_position", "Starting Grid Position", "int", 1, 34, "slot (1-34)", "Numbered grid slot on Sunday (1 = pole; leave blank / check Grid Missing for pit-lane start)."),
    "grid_missing": FeatureSpec("grid_missing", "Pit-Lane Start / Grid Missing", "bool", 0, 1, "flag (0/1)", "1 if starting from pit lane (grid = 0 in Ergast), 0 otherwise."),
    "qualifying_position": FeatureSpec("qualifying_position", "Qualifying Classification", "int", 1, 34, "pos (1-34)", "Official Saturday qualifying rank before grid penalties. Not applicable before 1994: leave blank and set Qualifying Data Missing = 1."),
    "q1_gap_percent": FeatureSpec("q1_gap_percent", "Q1 Gap to Fastest Lap", "float", 0.0, 100.0, "% slower", "Percentage slower than session's fastest Q1 lap (0.0 = fastest in Q1; valid 0-100%). Not applicable before 1994: leave blank and set Qualifying Data Missing = 1."),
    "q1_gap_observed": FeatureSpec("q1_gap_observed", "Q1 Time Observed", "bool", 0, 1, "flag (0/1)", "1 if Q1 time was directly recorded, 0 if estimated/missing."),
    "reached_q2": FeatureSpec("reached_q2", "Reached Q2", "bool", 0, 1, "flag (0/1)", "1 if driver advanced to Q2 (knockout era 2006+). Not applicable before the 2006 knockout format: leave blank and set Qualifying Data Missing = 1."),
    "reached_q3": FeatureSpec("reached_q3", "Reached Q3 (Top 10)", "bool", 0, 1, "flag (0/1)", "1 if driver reached top-10 Q3 shootout (knockout era 2006+)."),
    "qualifying_missing": FeatureSpec("qualifying_missing", "Qualifying Data Missing", "bool", 0, 1, "flag (0/1)", "1 if no qualifying session record exists for this entry."),
    "driver_form_podium_rate": FeatureSpec("driver_form_podium_rate", "Driver Form: Podium Rate (Last 5)", "float", 0.0, 1.0, "share (0-1)", "Fraction of driver's last 5 started races finished on the podium."),
    "driver_form_mean_finish": FeatureSpec("driver_form_mean_finish", "Driver Form: Mean Finish (Last 5)", "float", 1.0, 34.0, "pos (1-34)", "Average finishing order over driver's last 5 started races."),
    "driver_form_quali_gap": FeatureSpec("driver_form_quali_gap", "Driver Form: Mean Q1 Gap (Last 5)", "float", 0.0, 100.0, "% slower", "Average Q1 pace gap (%) over driver's last 5 timed qualifying sessions."),
    "driver_career_starts": FeatureSpec("driver_career_starts", "Driver Prior Career Starts", "int", 0, 450, "races", "Number of Grand Prix starts strictly before this race (0 = debut)."),
    "constructor_form_podium_rate": FeatureSpec("constructor_form_podium_rate", "Constructor Form: Podium Rate (Last 5)", "float", 0.0, 1.0, "share (0-1)", "Share of constructor's car entries on the podium over last 5 races."),
    "constructor_form_mechanical_rate": FeatureSpec("constructor_form_mechanical_rate", "Constructor Form: Mechanical DNF Rate", "float", 0.0, 1.0, "share (0-1)", "Share of constructor's starts ending in mechanical retirement over last 5 races."),
    "driver_standing_rank": FeatureSpec("driver_standing_rank", "Pre-Race Driver Championship Rank", "int", 1, 120, "rank", "Driver WDC rank entering the weekend (from previous round). Not applicable at a season opener: leave blank and set Driver Standings Missing = 1."),
    "driver_standing_points": FeatureSpec("driver_standing_points", "Pre-Race Driver Points", "float", 0.0, 700.0, "pts", "Cumulative WDC points entering this round."),
    "driver_standing_missing": FeatureSpec("driver_standing_missing", "Driver Standings Missing", "bool", 0, 1, "flag (0/1)", "1 for Round 1 season openers or driver's first entry of season."),
    "constructor_standing_rank": FeatureSpec("constructor_standing_rank", "Pre-Race Constructor Rank", "int", 1, 40, "rank", "Constructor WCC rank entering the weekend (from previous round). Not applicable at a season opener: leave blank and set Constructor Standings Missing = 1."),
    "constructor_standing_points": FeatureSpec("constructor_standing_points", "Pre-Race Constructor Points", "float", 0.0, 1000.0, "pts", "Cumulative WCC points entering this round."),
    "constructor_standing_missing": FeatureSpec("constructor_standing_missing", "Constructor Standings Missing", "bool", 0, 1, "flag (0/1)", "1 for Round 1 season openers where prior standings do not exist."),
    "round": FeatureSpec("round", "Season Round Number", "int", 1, 25, "round (1-25)", "Championship round number within the season."),
    "field_size": FeatureSpec("field_size", "Race Field Size", "int", 6, 34, "cars", "Number of entrants expected to start the Grand Prix."),
    "driver_age_years": FeatureSpec("driver_age_years", "Driver Age on Race Day", "float", 17.0, 60.0, "years", "Driver age in years on the date of the race."),
    "is_home": FeatureSpec("is_home", "Home Grand Prix", "bool", 0, 1, "flag (0/1)", "1 if circuit country matches driver's nationality, 0 otherwise."),
}


def validate_manual_features(raw_inputs: Dict[str, Any]) -> Tuple[Optional[Dict[str, float]], List[str]]:
    """
    Validate all 24 pre-race feature values against Milestone 1 data-justified ranges.
    Returns (clean_dict, []) when valid, or (None, errors) if any required value
    is missing or out of range so NO probability is returned.
    """
    errors: List[str] = []
    cleaned: Dict[str, float] = {}

    def _flag_is_one(raw_val: Any) -> bool:
        try:
            if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
                return False
            return float(raw_val) == 1.0
        except (TypeError, ValueError):
            return False

    grid_is_missing = _flag_is_one(raw_inputs.get("grid_missing", 0))
    quali_is_missing = _flag_is_one(raw_inputs.get("qualifying_missing", 0))
    drv_st_missing = _flag_is_one(raw_inputs.get("driver_standing_missing", 0))
    con_st_missing = _flag_is_one(raw_inputs.get("constructor_standing_missing", 0))

    # Conditional missingness: if user explicitly flags a block as missing (e.g. Round 1 opener
    # or pit-lane start), the corresponding numeric slot can be blank -> np.nan for the imputer.
    conditionally_optional = set()
    if grid_is_missing:
        conditionally_optional.add("grid_position")
    if quali_is_missing:
        conditionally_optional.update({"qualifying_position", "q1_gap_percent", "reached_q2", "reached_q3"})
    if drv_st_missing:
        conditionally_optional.update({"driver_standing_rank", "driver_standing_points"})
    if con_st_missing:
        conditionally_optional.update({"constructor_standing_rank", "constructor_standing_points"})

    for fname in FEATURES:
        spec = FEATURE_SPECS[fname]
        val = raw_inputs.get(fname, None)

        if val is None or (isinstance(val, str) and val.strip() == ""):
            if fname in conditionally_optional:
                cleaned[fname] = np.nan
                continue
            errors.append(f"Missing required value for '{spec.label}' ({fname}).")
            continue

        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"Invalid numeric format for '{spec.label}': '{val}'.")
            continue

        if np.isnan(num) or np.isinf(num):
            if fname in conditionally_optional:
                cleaned[fname] = np.nan
                continue
            errors.append(f"'{spec.label}' cannot be NaN or infinite.")
            continue

        if spec.dtype == "int" and not num.is_integer():
            errors.append(f"'{spec.label}' must be a whole integer (got {val}).")
            continue

        if spec.dtype == "bool" and num not in (0.0, 1.0):
            errors.append(f"'{spec.label}' must be a binary flag 0 or 1 (got {val}).")
            continue

        if num < spec.min_val or num > spec.max_val:
            errors.append(
                f"'{spec.label}' = {num:g} is outside the valid range [{spec.min_val:g}, {spec.max_val:g}] {spec.unit}."
            )
            continue

        cleaned[fname] = float(num)

    # Logical cross-field checks (run on fields that parsed cleanly)
    def _valid_num(name: str) -> Optional[float]:
        val = cleaned.get(name)
        if val is None or np.isnan(val):
            return None
        return float(val)

    field_size = _valid_num("field_size")
    grid_pos = _valid_num("grid_position")
    quali_pos = _valid_num("qualifying_position")
    if field_size is not None and grid_pos is not None and grid_pos > field_size:
        errors.append(
            f"'Starting Grid Position' ({grid_pos:g}) cannot exceed 'Race Field Size' ({field_size:g})."
        )
    if field_size is not None and quali_pos is not None and quali_pos > field_size:
        errors.append(
            f"'Qualifying Classification' ({quali_pos:g}) cannot exceed 'Race Field Size' ({field_size:g})."
        )

    reached_q2 = _valid_num("reached_q2")
    reached_q3 = _valid_num("reached_q3")
    if reached_q3 == 1.0 and reached_q2 == 0.0:
        errors.append("'Reached Q3 (Top 10)' cannot be 1 when 'Reached Q2' is 0.")

    quali_missing_val = _valid_num("qualifying_missing")
    q1_obs_val = _valid_num("q1_gap_observed")
    if quali_missing_val == 1.0:
        if reached_q3 == 1.0 or reached_q2 == 1.0:
            errors.append("'Qualifying Data Missing' cannot be 1 when 'Reached Q2' or 'Reached Q3' is 1.")
        if q1_obs_val == 1.0:
            errors.append("'Qualifying Data Missing' cannot be 1 when 'Q1 Time Observed' is 1.")

    if errors:
        return None, errors
    return cleaned, []


# ---------------------------------------------------------------------------
# Exact Milestone 1 Feature Engineering Pipeline from CSVs (Sections 2, 4, 5)
# ---------------------------------------------------------------------------

MECHANICAL_STATUSES = {
    "Engine", "Gearbox", "Transmission", "Clutch", "Hydraulics", "Electrical", "Radiator",
    "Suspension", "Brakes", "Differential", "Overheating", "Mechanical", "Driveshaft",
    "Fuel pressure", "Water pressure", "Throttle", "Steering", "Electronics", "Heat shield fire",
    "Exhaust", "Oil leak", "Water leak", "Fuel pump", "Track rod", "Oil pressure", "Engine fire",
    "Engine misfire", "Pneumatics", "Wheel bearing", "Fuel system", "Oil line", "Launch control",
    "Power loss", "Drivetrain", "Ignition", "Battery", "Halfshaft", "Crankshaft", "Alternator",
    "Oil pump", "Fuel leak", "Injection", "Distributor", "Turbo", "CV joint", "Water pump",
    "Spark plugs", "Fuel pipe", "Oil pipe", "Axle", "Water pipe", "Magneto", "Supercharger",
    "Power Unit", "ERS", "Cooling system", "Brake duct", "Undertray", "Wheel", "Wheel nut",
    "Wheel rim", "Front wing", "Rear wing", "Broken wing", "Fire", "Vibrations",
    "Chassis", "Fuel", "Technical", "Handling", "Retired",
    "Puncture", "Tyre", "Tyre puncture", "Safety belt",
}

NATIONALITY_TO_COUNTRY = {
    "American": "United States", "Argentine": "Argentina", "Argentinian": "Argentina",
    "Australian": "Australia", "Austrian": "Austria", "Belgian": "Belgium", "Brazilian": "Brazil",
    "British": "United Kingdom", "Canadian": "Canada", "Chilean": "Chile", "Chinese": "China",
    "Colombian": "Colombia", "Czech": "Czech Republic", "Danish": "Denmark",
    "Dutch": "Netherlands", "Finnish": "Finland", "French": "France", "German": "Germany",
    "East German": "Germany", "Rhodesian": "Zimbabwe",
    "Hungarian": "Hungary", "Indian": "India", "Indonesian": "Indonesia", "Irish": "Ireland",
    "Italian": "Italy", "Japanese": "Japan", "Liechtensteiner": "Liechtenstein",
    "Malaysian": "Malaysia", "Mexican": "Mexico", "Monegasque": "Monaco",
    "New Zealander": "New Zealand", "Polish": "Poland", "Portuguese": "Portugal",
    "Russian": "Russia", "South African": "South Africa", "Spanish": "Spain",
    "Swedish": "Sweden", "Swiss": "Switzerland", "Thai": "Thailand", "Uruguayan": "Uruguay",
    "Venezuelan": "Venezuela",
}
COUNTRY_FIXES = {"USA": "United States", "UK": "United Kingdom", "UAE": "United Arab Emirates"}


def _to_seconds(series: pd.Series) -> pd.Series:
    def convert(value):
        if pd.isna(value):
            return np.nan
        total = 0.0
        for part in str(value).split(":"):
            total = total * 60.0 + float(part)
        return total

    return series.map(convert)


def build_m1_feature_table(data_dir: Path) -> pd.DataFrame:
    """Recompute the full Milestone 1 leakage-safe feature table from the raw CSVs."""
    tables = [
        "circuits", "constructors", "constructor_standings",
        "drivers", "driver_standings", "races", "results", "qualifying", "status",
    ]
    clean: Dict[str, pd.DataFrame] = {}
    for name in tables:
        df = pd.read_csv(data_dir / f"{name}.csv", dtype=str, keep_default_na=False)
        df = df.mask(df.isin([r"\N", ""]))
        for col in df.columns:
            conv = pd.to_numeric(df[col], errors="coerce")
            if conv.notna().sum() == df[col].notna().sum():
                df[col] = conv
        clean[name] = df

    clean["races"]["date"] = pd.to_datetime(clean["races"]["date"])
    clean["drivers"]["dob"] = pd.to_datetime(clean["drivers"]["dob"])
    for sess in ["q1", "q2", "q3"]:
        clean["qualifying"][f"{sess}_seconds"] = _to_seconds(clean["qualifying"][sess])

    # Section 2.3: fix shared-drive duplicates by keeping best positionOrder
    results_unique = (
        clean["results"]
        .sort_values(["raceId", "driverId", "positionOrder"])
        .drop_duplicates(["raceId", "driverId"], keep="first")
        .reset_index(drop=True)
    )

    # Section 2.5: expected_to_start vs actually_started
    results_unique["expected_to_start"] = ~results_unique["positionText"].isin(["F"])
    results_unique["actually_started"] = ~(
        results_unique["positionText"].isin(["W", "F"])
        | (results_unique["laps"].eq(0) & results_unique["grid"].eq(0))
    )
    results_unique["grid_position"] = results_unique["grid"].replace(0, np.nan)
    results_unique["grid_missing"] = results_unique["grid_position"].isna()

    entries = (
        results_unique
        .merge(
            clean["races"][["raceId", "year", "round", "circuitId", "date", "name"]].rename(columns={"name": "race_name"}),
            on="raceId",
        )
        .merge(
            clean["circuits"][["circuitId", "name", "country"]].rename(columns={"name": "circuit_name", "country": "circuit_country"}),
            on="circuitId",
        )
        .merge(
            clean["drivers"][["driverId", "forename", "surname", "nationality", "dob"]].rename(columns={"nationality": "driver_nationality"}),
            on="driverId",
        )
        .merge(
            clean["constructors"][["constructorId", "name"]].rename(columns={"name": "constructor_name"}),
            on="constructorId",
        )
        .merge(clean["status"], on="statusId")
        .merge(
            clean["qualifying"][["raceId", "driverId", "position", "q1_seconds", "q2_seconds", "q3_seconds"]].rename(
                columns={"position": "qualifying_position"}
            ),
            on=["raceId", "driverId"],
            how="left",
        )
    )

    entries["podium"] = (entries["positionOrder"] <= 3).astype(int)
    # Section 2.6: exclude Indianapolis 500
    entries = entries[entries["race_name"] != "Indianapolis 500"].reset_index(drop=True)

    # Section 4.2: Home GP flag
    entries["driver_country"] = entries["driver_nationality"].str.strip().map(NATIONALITY_TO_COUNTRY)
    entries["race_country"] = entries["circuit_country"].replace(COUNTRY_FIXES)
    entries["is_home"] = np.where(entries["driver_country"].isna(), np.nan, entries["driver_country"] == entries["race_country"])

    # Section 4.3: Mechanical DNF
    entries["race_max_laps"] = entries.groupby("raceId")["laps"].transform("max")
    entries["mechanical_dnf"] = (
        entries["actually_started"]
        & entries["laps"].lt(entries["race_max_laps"])
        & entries["status"].isin(MECHANICAL_STATUSES)
    )

    cohort = entries[(entries["year"] >= COHORT_START) & entries["expected_to_start"]].copy()

    # Section 5.4: Leakage-safe recent form
    entries_sorted = entries.sort_values(["driverId", "date", "raceId"]).copy()
    raced = entries_sorted[entries_sorted["actually_started"]].copy()
    by_raced = raced.groupby("driverId", sort=False)
    raced["driver_form_podium_rate"] = by_raced["podium"].transform(lambda s: s.shift(1).rolling(HISTORY_WINDOW, min_periods=1).mean())
    raced["driver_form_mean_finish"] = by_raced["positionOrder"].transform(lambda s: s.shift(1).rolling(HISTORY_WINDOW, min_periods=1).mean())
    raced["driver_career_starts"] = by_raced.cumcount()

    fastest_in_race = entries_sorted.groupby("raceId")["q1_seconds"].transform("min")
    entries_sorted["q1_gap_this_race"] = 100.0 * (entries_sorted["q1_seconds"] / fastest_in_race - 1.0)

    def quali_form(gaps: pd.Series) -> pd.Series:
        prior = gaps.shift(1)
        rolled = prior.dropna().rolling(HISTORY_WINDOW, min_periods=1).mean()
        return rolled.reindex(prior.index).ffill()

    entries_sorted["driver_form_quali_gap"] = entries_sorted.groupby("driverId", sort=False)["q1_gap_this_race"].transform(quali_form)

    form_source = (
        entries_sorted[["raceId", "driverId"]]
        .merge(raced[["raceId", "driverId", "driver_form_podium_rate", "driver_form_mean_finish", "driver_career_starts"]], on=["raceId", "driverId"], how="left")
        .merge(entries_sorted[["raceId", "driverId", "driver_form_quali_gap"]], on=["raceId", "driverId"], how="left")
    )

    team_race = (
        entries.dropna(subset=["constructorId"])
        .groupby(["constructorId", "raceId", "date"], as_index=False)
        .agg(cars=("podium", "size"), podiums=("podium", "sum"), mechanical=("mechanical_dnf", "sum"), starts=("actually_started", "sum"))
        .sort_values(["constructorId", "date", "raceId"])
    )
    by_team = team_race.groupby("constructorId", sort=False)
    for fld in ["cars", "podiums", "mechanical", "starts"]:
        team_race[f"prior_{fld}"] = by_team[fld].transform(lambda s: s.shift(1).rolling(HISTORY_WINDOW, min_periods=1).sum())
    team_race["constructor_form_podium_rate"] = team_race["prior_podiums"] / team_race["prior_cars"]
    team_race["constructor_form_mechanical_rate"] = team_race["prior_mechanical"] / team_race["prior_starts"]

    model_table = (
        cohort
        .merge(form_source, on=["raceId", "driverId"], how="left")
        .merge(team_race[["raceId", "constructorId", "constructor_form_podium_rate", "constructor_form_mechanical_rate"]], on=["raceId", "constructorId"], how="left")
    )

    # Section 5.5: Standings strictly before race (backward as-of join)
    def standings_before_race(target: pd.DataFrame, st_table: pd.DataFrame, entity: str, prefix: str) -> pd.DataFrame:
        src = (
            st_table
            .merge(clean["races"][["raceId", "date", "year"]], on="raceId")
            .rename(columns={"date": "source_date", "position": f"{prefix}_rank", "points": f"{prefix}_points"})
            [["year", entity, "source_date", f"{prefix}_rank", f"{prefix}_points"]]
            .sort_values("source_date")
        )
        left = target[["date", "year", entity]].copy()
        left["_row"] = np.arange(len(target))
        left = left.dropna(subset=[entity]).sort_values("date")
        src[entity] = src[entity].astype("int64")
        left[entity] = left[entity].astype("int64")
        joined = pd.merge_asof(
            left, src, left_on="date", right_on="source_date", by=["year", entity],
            direction="backward", allow_exact_matches=False,
        ).set_index("_row")
        return joined[[f"{prefix}_rank", f"{prefix}_points"]].reindex(range(len(target))).set_axis(target.index)

    for entity, tbl_name, prefix in [
        ("driverId", "driver_standings", "driver_standing"),
        ("constructorId", "constructor_standings", "constructor_standing"),
    ]:
        model_table = pd.concat([model_table, standings_before_race(model_table, clean[tbl_name], entity, prefix)], axis=1)

    model_table["driver_standing_missing"] = model_table["driver_standing_rank"].isna()
    model_table["constructor_standing_missing"] = model_table["constructor_standing_rank"].isna()

    # Section 5.6 & 5.8: Normalized Q1 gap + driver-history fill
    fastest_q1 = model_table.groupby("raceId")["q1_seconds"].transform("min")
    model_table["q1_gap_percent"] = 100.0 * (model_table["q1_seconds"] / fastest_q1 - 1.0)
    model_table.loc[model_table["q1_gap_percent"].gt(IMPLAUSIBLE_GAP), "q1_gap_percent"] = np.nan
    model_table["q1_gap_observed"] = model_table["q1_gap_percent"].notna()
    model_table["q1_gap_percent"] = model_table["q1_gap_percent"].fillna(model_table["driver_form_quali_gap"])

    knockout = model_table["year"] >= KNOCKOUT_FROM
    model_table["reached_q2"] = model_table["q2_seconds"].notna().where(knockout)
    model_table["reached_q3"] = model_table["q3_seconds"].notna().where(knockout)
    model_table["qualifying_missing"] = model_table["qualifying_position"].isna()
    model_table["driver_age_years"] = (model_table["date"] - model_table["dob"]).dt.days / 365.25
    model_table["field_size"] = model_table.groupby("raceId")["driverId"].transform("size")

    for col in FEATURES:
        model_table[col] = model_table[col].astype(float)

    model_table["driver_full_name"] = (model_table["forename"] + " " + model_table["surname"]).str.strip()
    return model_table