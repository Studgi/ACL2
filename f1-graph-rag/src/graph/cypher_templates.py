# src/graph/cypher_templates.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

from src.graph.neo4j_client import Neo4jClient, RetrievalResult

# A race entry whose status is one of these never started the race, so it is neither a
# classified finish nor a retirement.  Counting them would inflate a constructor's DNF
# rate and list non-starters as retirements.  One definition, used by every template
# that measures reliability, so the Cypher, the evaluation and the README agree.
# Any status not in this list and not {'Finished', '+N Lap(s)'} counts as a DNF, so a
# status we have not enumerated can never fall through silently.
NON_STARTER_STATUSES = [
    "Did not qualify",
    "Did not prequalify",
    "Withdrew",
    "107% Rule",
]


@dataclass
class SelectedTemplate:
    name: str
    cypher: str
    params: Dict[str, Any]
    graph_cypher: Optional[str] = None
    scope_note: str = "Ergast Formula 1 Knowledge Graph (1950-2024)."


def select_and_run_template(
    client: Neo4jClient,
    intent: str,
    question: str,
    entities: Dict[str, Any],
) -> RetrievalResult:
    """Route (intent, entities, question aspect) to a deterministic parameterised Cypher template."""
    q = question.lower()
    tpl = _dispatch_template(intent, q, entities)
    return client.run_template(
        template_name=tpl.name,
        cypher=tpl.cypher,
        params=tpl.params,
        graph_cypher=tpl.graph_cypher,
        scope_note=tpl.scope_note,
    )


def _dispatch_template(intent: str, q: str, e: Dict[str, Any]) -> SelectedTemplate:
    driver_id = e["driver"]["driverId"] if "driver" in e else None
    driver2_id = e["driver2"]["driverId"] if "driver2" in e else None
    constructor_id = e["constructor"]["constructorId"] if "constructor" in e else None
    circuit_id = e["circuit"]["circuitId"] if "circuit" in e else None
    race_name = e.get("race_name")
    season = e.get("season")
    start_year = e.get("start_year", season)
    end_year = e.get("end_year", season)

    # ------------------------------------------------------------------
    # 1. DRIVER PERFORMANCE (4 distinct question types: circuit record,
    #    season stats, career totals, year-range summary)
    # ------------------------------------------------------------------
    if intent == "driver_performance":
        if circuit_id is not None:
            cypher = """
            MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
            MATCH (res)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
            MATCH (r)-[:IN_SEASON]->(s:Season)
            WHERE ($startYear IS NULL OR s.year >= $startYear)
              AND ($endYear IS NULL OR s.year <= $endYear)
            RETURN d.forename + ' ' + d.surname AS driver,
                   c.circuit_name AS circuit,
                   count(res) AS starts,
                   sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
                   sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
                   round(avg(res.positionOrder), 2) AS avg_finish,
                   round(sum(res.points), 2) AS total_points,
                   min(s.year) AS first_year,
                   max(s.year) AS last_year
            """
            graph_cypher = """
            MATCH p1 = (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId}),
                  p2 = (res)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
            WHERE ($startYear IS NULL OR r.year >= $startYear)
              AND ($endYear IS NULL OR r.year <= $endYear)
            RETURN p1, p2 LIMIT 12
            """
            return SelectedTemplate(
                name="driver_performance_at_circuit",
                cypher=cypher,
                params={"driverId": driver_id, "circuitId": circuit_id, "startYear": start_year, "endYear": end_year},
                graph_cypher=graph_cypher,
                scope_note="Grand Prix race results at the specified circuit (excludes sprint races).",
            )

        cypher = """
        MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
        MATCH (res)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
        MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
        WHERE ($startYear IS NULL OR s.year >= $startYear)
          AND ($endYear IS NULL OR s.year <= $endYear)
          AND ($constructorId IS NULL OR con.constructorId = $constructorId)
        RETURN d.forename + ' ' + d.surname AS driver,
               collect(DISTINCT con.constructor_name) AS constructors,
               count(res) AS starts,
               sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
               sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
               round(sum(res.points), 2) AS total_points,
               round(avg(res.positionOrder), 2) AS avg_finish,
               min(s.year) AS from_year,
               max(s.year) AS to_year
        """
        graph_cypher = """
        MATCH p1 = (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId}),
              p2 = (res)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
              p3 = (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
        WHERE ($startYear IS NULL OR s.year >= $startYear)
          AND ($endYear IS NULL OR s.year <= $endYear)
          AND ($constructorId IS NULL OR con.constructorId = $constructorId)
        RETURN p1, p2, p3 LIMIT 12
        """
        return SelectedTemplate(
            name="driver_performance_summary",
            cypher=cypher,
            params={"driverId": driver_id, "constructorId": constructor_id, "startYear": start_year, "endYear": end_year},
            graph_cypher=graph_cypher,
            scope_note="Grand Prix race results only (sprint points are not in Result nodes).",
        )

    # ------------------------------------------------------------------
    # 2. CONSTRUCTOR PERFORMANCE (season points/wins, reliability over
    #    a period, circuit record, driver contributions)
    # ------------------------------------------------------------------
    if intent == "constructor_performance":
        cypher = """
        MATCH (res:Result)-[:FOR_CONSTRUCTOR]->(con:Constructor {constructorId: $constructorId})
        MATCH (res)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
        MATCH (res)-[:HAS_STATUS]->(st:Status)
        // The year filter must NOT sit under an OPTIONAL MATCH: there it only
        // decides whether the optional pattern binds, never drops a row, which
        // silently returned the constructor's entire history.
        WHERE ($startYear IS NULL OR s.year >= $startYear)
          AND ($endYear IS NULL OR s.year <= $endYear)
          AND NOT st.status IN $nonStarterStatuses
          AND ($circuitId IS NULL OR EXISTS {
                MATCH (r)-[:AT_CIRCUIT]->(ci:Circuit) WHERE ci.circuitId = $circuitId
              })
        WITH con, count(res) AS entries,
             sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified_finishes,
             sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
             sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
             round(sum(res.points), 2) AS total_points,
             min(s.year) AS from_year,
             max(s.year) AS to_year
        RETURN con.constructor_name AS constructor,
               from_year, to_year, entries, classified_finishes,
               entries - classified_finishes AS dnfs,
               round(100.0 * classified_finishes / CASE WHEN entries = 0 THEN 1 ELSE entries END, 2) AS finish_rate_pct,
               wins, podiums, total_points
        """
        return SelectedTemplate(
            name="constructor_performance_and_reliability",
            cypher=cypher,
            params={"constructorId": constructor_id, "startYear": start_year, "endYear": end_year,
                    "circuitId": circuit_id, "nonStarterStatuses": NON_STARTER_STATUSES},
            graph_cypher=None,  # Pure aggregation -> scalar/table summary
            scope_note="Race starts only: entries that never started (did not qualify, did not prequalify, withdrew, 107% rule) are excluded from the denominator. A classified finish is 'Finished' or a lapped '+N Lap(s)' status; every other started entry counts as a DNF. Excludes sprint races.",
        )

    # ------------------------------------------------------------------
    # 3. HEAD-TO-HEAD (shared races finish count, teammate comparison,
    #    qualifying head-to-head, points in shared races)
    # ------------------------------------------------------------------
    if intent == "head_to_head":
        # "qualif" is matched without a trailing boundary so that qualifying,
        # qualified and outqualified all route here.
        if re.search(r"qualif|\bpole", q):
            cypher = """
            MATCH (q1:Qualifying)-[:BY_DRIVER]->(d1:Driver {driverId: $driver1Id}),
                  (q1)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(q2:Qualifying)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2Id}),
                  (q1)-[:FOR_CONSTRUCTOR]->(c1:Constructor),
                  (q2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
            WHERE ($startYear IS NULL OR r.year >= $startYear)
              AND ($endYear IS NULL OR r.year <= $endYear)
              AND ($constructorId IS NULL OR (c1.constructorId = $constructorId AND c2.constructorId = $constructorId))
            RETURN d1.forename + ' ' + d1.surname AS driver_1,
                   d2.forename + ' ' + d2.surname AS driver_2,
                   count(r) AS shared_qualifyings,
                   sum(CASE WHEN q1.position < q2.position THEN 1 ELSE 0 END) AS driver_1_ahead,
                   sum(CASE WHEN q2.position < q1.position THEN 1 ELSE 0 END) AS driver_2_ahead,
                   min(r.year) AS from_year, max(r.year) AS to_year
            """
            return SelectedTemplate(
                name="head_to_head_qualifying",
                cypher=cypher,
                params={"driver1Id": driver_id, "driver2Id": driver2_id, "constructorId": constructor_id, "startYear": start_year, "endYear": end_year},
                scope_note="Shared qualifying sessions present in qualifying.csv.",
            )

        cypher = """
        MATCH (r1:Result)-[:BY_DRIVER]->(d1:Driver {driverId: $driver1Id}),
              (r1)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2Id}),
              (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor),
              (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
        WHERE ($startYear IS NULL OR r.year >= $startYear)
          AND ($endYear IS NULL OR r.year <= $endYear)
          AND ($constructorId IS NULL OR (c1.constructorId = $constructorId AND c2.constructorId = $constructorId))
        RETURN d1.forename + ' ' + d1.surname AS driver_1,
               d2.forename + ' ' + d2.surname AS driver_2,
               count(r) AS shared_races,
               sum(CASE WHEN r1.positionOrder < r2.positionOrder THEN 1 ELSE 0 END) AS driver_1_ahead,
               sum(CASE WHEN r2.positionOrder < r1.positionOrder THEN 1 ELSE 0 END) AS driver_2_ahead,
               round(sum(r1.points), 2) AS driver_1_points,
               round(sum(r2.points), 2) AS driver_2_points,
               min(r.year) AS from_year, max(r.year) AS to_year
        """
        graph_cypher = """
        MATCH p1 = (r1:Result)-[:BY_DRIVER]->(d1:Driver {driverId: $driver1Id}),
              p2 = (r1)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2Id}),
              (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor),
              (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
        WHERE ($startYear IS NULL OR r.year >= $startYear)
          AND ($endYear IS NULL OR r.year <= $endYear)
          AND ($constructorId IS NULL OR (c1.constructorId = $constructorId AND c2.constructorId = $constructorId))
        RETURN p1, p2 LIMIT 10
        """
        return SelectedTemplate(
            name="head_to_head_races",
            cypher=cypher,
            params={"driver1Id": driver_id, "driver2Id": driver2_id, "constructorId": constructor_id, "startYear": start_year, "endYear": end_year},
            graph_cypher=graph_cypher,
            scope_note="All shared Grand Prix races where both drivers appeared (ranked by positionOrder).",
        )

    # ------------------------------------------------------------------
    # 4. RACE & CIRCUIT FACTS (race podium/winner, fastest lap,
    #    circuit location, races hosted at circuit)
    # ------------------------------------------------------------------
    if intent == "race_circuit_facts":
        if circuit_id is not None and not season and re.search(r"\b(where|location|country|located|altitude|lat|city)\b", q):
            cypher = """
            MATCH (c:Circuit {circuitId: $circuitId})
            OPTIONAL MATCH (r:Race)-[:AT_CIRCUIT]->(c)
            RETURN c.circuit_name AS circuit,
                   c.circuit_loc AS city,
                   c.circuit_country AS country,
                   c.alt AS altitude_m,
                   count(r) AS total_races_hosted,
                   min(r.year) AS first_race_year,
                   max(r.year) AS latest_race_year
            """
            return SelectedTemplate(
                name="circuit_location_and_history",
                cypher=cypher,
                params={"circuitId": circuit_id},
                scope_note="Circuit metadata and total F1 Championship races hosted (1950-2024).",
            )

        if circuit_id is not None and not season and re.search(r"\b(how\s+many|hosted|held|most\s+wins)\b", q):
            cypher = """
            MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
            OPTIONAL MATCH (res:Result {positionOrder: 1})-[:FOR_RACE]->(r)
            OPTIONAL MATCH (res)-[:BY_DRIVER]->(d:Driver)
            RETURN c.circuit_name AS circuit,
                   count(DISTINCT r) AS races_held,
                   min(r.year) AS first_year,
                   max(r.year) AS last_year,
                   collect(DISTINCT r.name)[0..5] AS grand_prix_names
            """
            return SelectedTemplate(
                name="circuit_races_held",
                cypher=cypher,
                params={"circuitId": circuit_id},
            )

        # Race winner, podium & fastest lap for a specific Grand Prix + year
        cypher = """
        MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
        WHERE ($season IS NULL OR r.year = $season)
          AND ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
          AND ($circuitId IS NULL OR c.circuitId = $circuitId)
        MATCH (res:Result)-[:FOR_RACE]->(r)
        MATCH (res)-[:BY_DRIVER]->(d:Driver)
        MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
        WHERE res.positionOrder <= 3 OR res.rank = 1
        RETURN r.year AS season,
               r.name AS grand_prix,
               c.circuit_name AS circuit,
               res.positionOrder AS finish_position,
               d.forename + ' ' + d.surname AS driver,
               con.constructor_name AS constructor,
               res.points AS points,
               res.fastestLapTime AS fastest_lap_time,
               res.rank AS fastest_lap_rank
        ORDER BY r.year DESC, res.positionOrder ASC
        LIMIT 10
        """
        graph_cypher = """
        MATCH p1 = (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
              p2 = (res)-[:BY_DRIVER]->(d:Driver),
              p3 = (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
        WHERE ($season IS NULL OR r.year = $season)
          AND ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
          AND ($circuitId IS NULL OR c.circuitId = $circuitId)
          AND res.positionOrder <= 3
        RETURN p1, p2, p3 LIMIT 12
        """
        return SelectedTemplate(
            name="race_podium_and_fastest_lap",
            cypher=cypher,
            params={"season": season, "raceName": race_name, "circuitId": circuit_id},
            graph_cypher=graph_cypher,
            scope_note="Top-3 podium finishers and fastest lap holder for matching Grand Prix race(s).",
        )

    # ------------------------------------------------------------------
    # 5. QUALIFYING & GRID (grid-to-finish gains, pole positions,
    #    Q3 appearances, race qualifying top 10)
    # ------------------------------------------------------------------
    if intent == "qualifying_grid":
        # "positions" alone is too broad - it also appears in "pole positions",
        # which is a qualifying-stats question, not a places-gained one.
        if (
            re.search(r"\b(gain|gained|gains|places|climb|overtook)\b|\bfrom\s+the\s+grid\b", q)
            and not re.search(r"\bpole", q)
        ):
            cypher = """
            MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)
            MATCH (res)-[:BY_DRIVER]->(d:Driver)
            MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
            WHERE res.grid > 0
              AND ($season IS NULL OR r.year = $season)
              AND ($circuitId IS NULL OR c.circuitId = $circuitId)
              AND ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
              AND ($driverId IS NULL OR d.driverId = $driverId)
            WITH r, c, d, con, res, (res.grid - res.positionOrder) AS places_gained
            RETURN r.year AS season,
                   r.name AS grand_prix,
                   d.forename + ' ' + d.surname AS driver,
                   con.constructor_name AS constructor,
                   res.grid AS start_grid,
                   res.positionOrder AS finish_position,
                   places_gained
            ORDER BY places_gained DESC
            LIMIT 10
            """
            graph_cypher = """
            MATCH p1 = (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
                  p2 = (res)-[:BY_DRIVER]->(d:Driver)
            WHERE res.grid > 0
              AND ($season IS NULL OR r.year = $season)
              AND ($circuitId IS NULL OR c.circuitId = $circuitId)
              AND ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
            WITH p1, p2, (res.grid - res.positionOrder) AS places_gained
            ORDER BY places_gained DESC
            RETURN p1, p2 LIMIT 5
            """
            return SelectedTemplate(
                name="grid_to_finish_gains",
                cypher=cypher,
                params={"season": season, "circuitId": circuit_id, "raceName": race_name, "driverId": driver_id},
                graph_cypher=graph_cypher,
                scope_note="Excludes pit-lane starts (grid = 0); places_gained = grid - positionOrder.",
            )

        if driver_id is not None:
            cypher = """
            MATCH (ql:Qualifying)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
            MATCH (ql)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
            WHERE ($startYear IS NULL OR s.year >= $startYear)
              AND ($endYear IS NULL OR s.year <= $endYear)
            RETURN d.forename + ' ' + d.surname AS driver,
                   count(ql) AS qualifying_sessions,
                   sum(CASE WHEN ql.position = 1 THEN 1 ELSE 0 END) AS pole_positions,
                   sum(CASE WHEN ql.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances,
                   round(avg(ql.position), 2) AS avg_qualifying_position,
                   min(s.year) AS from_year, max(s.year) AS to_year
            """
            return SelectedTemplate(
                name="driver_qualifying_stats",
                cypher=cypher,
                params={"driverId": driver_id, "startYear": start_year, "endYear": end_year},
                scope_note="Based on Qualifying nodes (knockout Q1/Q2/Q3 format begins in 2006).",
            )

        cypher = """
        MATCH (ql:Qualifying)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)
        MATCH (ql)-[:BY_DRIVER]->(d:Driver)
        MATCH (ql)-[:FOR_CONSTRUCTOR]->(con:Constructor)
        WHERE ($season IS NULL OR r.year = $season)
          AND ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
          AND ($circuitId IS NULL OR c.circuitId = $circuitId)
        RETURN r.year AS season,
               r.name AS grand_prix,
               ql.position AS quali_position,
               d.forename + ' ' + d.surname AS driver,
               con.constructor_name AS constructor,
               ql.q1 AS q1, ql.q2 AS q2, ql.q3 AS q3
        ORDER BY r.year DESC, ql.position ASC
        LIMIT 10
        """
        return SelectedTemplate(
            name="race_qualifying_order",
            cypher=cypher,
            params={"season": season, "raceName": race_name, "circuitId": circuit_id},
            scope_note="Top-10 qualifying order from Qualifying nodes.",
        )

    # ------------------------------------------------------------------
    # 6. PIT STOPS & STRATEGY (fastest pit stop in race/circuit,
    #    average stops per driver, driver stops in specific race)
    # ------------------------------------------------------------------
    if intent == "pit_stops_strategy":
        if driver_id is not None and re.search(r"\b(average|avg|per\s+race)\b", q):
            cypher = """
            MATCH (ps:PitStop)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
            MATCH (ps)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
            WHERE ($startYear IS NULL OR s.year >= $startYear)
              AND ($endYear IS NULL OR s.year <= $endYear)
            WITH d, r, count(ps) AS stops_in_race, avg(ps.milliseconds) AS avg_ms
            RETURN d.forename + ' ' + d.surname AS driver,
                   count(r) AS races_with_pit_data,
                   round(avg(stops_in_race), 2) AS avg_stops_per_race,
                   round(avg(avg_ms) / 1000.0, 3) AS avg_pit_duration_sec
            """
            return SelectedTemplate(
                name="driver_average_pit_stops",
                cypher=cypher,
                params={"driverId": driver_id, "startYear": start_year, "endYear": end_year},
                scope_note="Pit stop data in Ergast covers seasons from 2011 onward.",
            )

        cypher = """
        MATCH (ps:PitStop)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit)
        MATCH (ps)-[:BY_DRIVER]->(d:Driver)
        WHERE ps.milliseconds IS NOT NULL
          AND ($season IS NULL OR r.year = $season)
          AND ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
          AND ($circuitId IS NULL OR c.circuitId = $circuitId)
          AND ($driverId IS NULL OR d.driverId = $driverId)
        RETURN r.year AS season,
               r.name AS grand_prix,
               d.forename + ' ' + d.surname AS driver,
               ps.stop AS stop_number,
               ps.lap AS lap,
               ps.duration AS duration_sec,
               ps.milliseconds AS milliseconds
        ORDER BY ps.milliseconds ASC
        LIMIT 10
        """
        graph_cypher = """
        MATCH p1 = (ps:PitStop)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
              p2 = (ps)-[:BY_DRIVER]->(d:Driver)
        WHERE ps.milliseconds IS NOT NULL
          AND ($season IS NULL OR r.year = $season)
          AND ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
          AND ($circuitId IS NULL OR c.circuitId = $circuitId)
          AND ($driverId IS NULL OR d.driverId = $driverId)
        WITH p1, p2, ps ORDER BY ps.milliseconds ASC
        RETURN p1, p2 LIMIT 5
        """
        return SelectedTemplate(
            name="fastest_or_driver_pit_stops",
            cypher=cypher,
            params={"season": season, "raceName": race_name, "circuitId": circuit_id, "driverId": driver_id},
            graph_cypher=graph_cypher,
            scope_note="Pit stop timing records (2011-2024); sorted by shortest duration.",
        )

    # ------------------------------------------------------------------
    # 7. SEASON & HISTORY (team changes between seasons, championship
    #    points leader, drivers per season/team, races in season)
    # ------------------------------------------------------------------
    if intent == "season_history":
        # Stems are matched without a trailing boundary so that changed, moved,
        # switching and transferred all route here.
        if start_year and end_year and start_year != end_year and re.search(r"\b(chang|switch|mov|transfer)", q):
            cypher = """
            MATCH (res:Result)-[:BY_DRIVER]->(d:Driver),
                  (res)-[:FOR_CONSTRUCTOR]->(c:Constructor),
                  (res)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season)
            WHERE s.year IN [$year1, $year2]
            WITH d, s.year AS yr, c, count(res) AS entries
            ORDER BY entries DESC, c.constructorId ASC
            WITH d, yr, collect(c)[0] AS primary_con
            WITH d, collect({yr: yr, con: primary_con}) AS seasons
            WHERE size(seasons) = 2
            WITH d,
                 head([x IN seasons WHERE x.yr = $year1 | x.con]) AS c1,
                 head([x IN seasons WHERE x.yr = $year2 | x.con]) AS c2
            WHERE c1 IS NOT NULL AND c2 IS NOT NULL AND c1.constructorId <> c2.constructorId
            RETURN d.forename + ' ' + d.surname AS driver,
                   c1.constructor_name AS old_team,
                   c2.constructor_name AS new_team,
                   $year1 AS from_season,
                   $year2 AS to_season
            ORDER BY driver ASC
            LIMIT 25
            """
            graph_cypher = """
            MATCH (res:Result)-[:BY_DRIVER]->(d:Driver),
                  (res)-[:FOR_CONSTRUCTOR]->(c:Constructor),
                  (res)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season)
            WHERE s.year IN [$year1, $year2]
            WITH d, s.year AS yr, c, count(res) AS entries
            ORDER BY entries DESC, c.constructorId ASC
            WITH d, yr, collect(c)[0] AS primary_con
            WITH d, collect({yr: yr, con: primary_con}) AS seasons
            WHERE size(seasons) = 2
            WITH d,
                 head([x IN seasons WHERE x.yr = $year1 | x.con]) AS c1,
                 head([x IN seasons WHERE x.yr = $year2 | x.con]) AS c2
            WHERE c1 IS NOT NULL AND c2 IS NOT NULL AND c1.constructorId <> c2.constructorId
            WITH d, c1, c2 LIMIT 8
            MATCH p1 = (res1:Result)-[:BY_DRIVER]->(d),
                  p2 = (res1)-[:FOR_CONSTRUCTOR]->(c1),
                  (res1)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(:Season {year: $year1})
            MATCH p3 = (res2:Result)-[:BY_DRIVER]->(d),
                  p4 = (res2)-[:FOR_CONSTRUCTOR]->(c2),
                  (res2)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(:Season {year: $year2})
            RETURN p1, p2, p3, p4 LIMIT 8
            """
            return SelectedTemplate(
                name="season_team_changes",
                cypher=cypher,
                params={"year1": start_year, "year2": end_year},
                graph_cypher=graph_cypher,
                scope_note="Drivers whose primary constructor (most Grand Prix entries in each season) changed between the two seasons.",
            )

        if re.search(r"\b(how\s+many\s+races|calendar|schedule)\b", q):
            cypher = """
            MATCH (r:Race)-[:IN_SEASON]->(s:Season)
            WHERE ($season IS NULL OR s.year = $season)
              AND ($startYear IS NULL OR s.year >= $startYear)
              AND ($endYear IS NULL OR s.year <= $endYear)
            MATCH (r)-[:AT_CIRCUIT]->(c:Circuit)
            RETURN min(s.year) AS from_season,
                   max(s.year) AS to_season,
                   count(r) AS total_races,
                   collect(r.name)[0..25] AS races
            """
            return SelectedTemplate(
                name="season_race_count",
                cypher=cypher,
                params={"season": season, "startYear": start_year, "endYear": end_year},
            )

        if constructor_id is not None and season is not None:
            cypher = """
            MATCH (res:Result)-[:FOR_CONSTRUCTOR]->(con:Constructor {constructorId: $constructorId}),
                  (res)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season {year: $season}),
                  (res)-[:BY_DRIVER]->(d:Driver)
            RETURN con.constructor_name AS constructor,
                   s.year AS season,
                   d.forename + ' ' + d.surname AS driver,
                   count(res) AS races_entered,
                   round(sum(res.points), 2) AS points
            ORDER BY points DESC
            LIMIT 10
            """
            return SelectedTemplate(
                name="season_constructor_drivers",
                cypher=cypher,
                params={"constructorId": constructor_id, "season": season},
            )

        # Default: Championship points leaders for a season or year range
        cypher = """
        MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
              (res)-[:BY_DRIVER]->(d:Driver),
              (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
        WHERE ($season IS NULL OR s.year = $season)
          AND ($startYear IS NULL OR s.year >= $startYear)
          AND ($endYear IS NULL OR s.year <= $endYear)
        RETURN min(s.year) AS from_season,
               max(s.year) AS to_season,
               d.forename + ' ' + d.surname AS driver,
               collect(DISTINCT con.constructor_name) AS teams,
               round(sum(res.points), 2) AS total_points,
               sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins
        ORDER BY total_points DESC, wins DESC
        LIMIT 10
        """
        return SelectedTemplate(
            name="season_points_leaders",
            cypher=cypher,
            params={"season": season, "startYear": start_year, "endYear": end_year},
            scope_note="Sum of Grand Prix points from Result nodes (excludes sprint race points from 2021+).",
        )

    # ------------------------------------------------------------------
    # 8. RETIREMENTS & RELIABILITY (3-hop status breakdown by driver,
    #    constructor, season, or specific race)
    # ------------------------------------------------------------------
    if intent == "retirements_reliability":
        if (race_name or circuit_id is not None) and season:
            cypher = """
            MATCH (res:Result)-[:FOR_RACE]->(r:Race {year: $season})-[:AT_CIRCUIT]->(c:Circuit),
                  (res)-[:BY_DRIVER]->(d:Driver),
                  (res)-[:FOR_CONSTRUCTOR]->(con:Constructor),
                  (res)-[:HAS_STATUS]->(st:Status)
            WHERE ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
              AND ($circuitId IS NULL OR c.circuitId = $circuitId)
              AND NOT (st.status = 'Finished' OR st.status STARTS WITH '+')
              AND NOT st.status IN $nonStarterStatuses
            RETURN r.year AS season,
                   r.name AS grand_prix,
                   d.forename + ' ' + d.surname AS driver,
                   con.constructor_name AS constructor,
                   st.status AS retirement_reason,
                   res.laps AS laps_completed
            ORDER BY res.laps DESC
            LIMIT 20
            """
            graph_cypher = """
            MATCH p1 = (res:Result)-[:FOR_RACE]->(r:Race {year: $season})-[:AT_CIRCUIT]->(c:Circuit),
                  p2 = (res)-[:BY_DRIVER]->(d:Driver),
                  p3 = (res)-[:HAS_STATUS]->(st:Status)
            WHERE ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
              AND ($circuitId IS NULL OR c.circuitId = $circuitId)
              AND NOT (st.status = 'Finished' OR st.status STARTS WITH '+')
            RETURN p1, p2, p3 LIMIT 10
            """
            return SelectedTemplate(
                name="race_retirements",
                cypher=cypher,
                params={"season": season, "raceName": race_name, "circuitId": circuit_id,
                        "nonStarterStatuses": NON_STARTER_STATUSES},
                graph_cypher=graph_cypher,
                scope_note="Drivers who started the race but were not classified. Entries that never started (did not qualify, did not prequalify, withdrew, 107% rule) are not retirements and are excluded.",
            )

        cypher = """
        MATCH (res:Result)-[:HAS_STATUS]->(st:Status),
              (res)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season),
              (res)-[:BY_DRIVER]->(d:Driver),
              (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
        WHERE NOT (st.status = 'Finished' OR st.status STARTS WITH '+')
          AND NOT st.status IN $nonStarterStatuses
          AND ($driverId IS NULL OR d.driverId = $driverId)
          AND ($constructorId IS NULL OR con.constructorId = $constructorId)
          AND ($startYear IS NULL OR s.year >= $startYear)
          AND ($endYear IS NULL OR s.year <= $endYear)
        RETURN st.status AS retirement_reason,
               count(res) AS occurrences,
               min(s.year) AS first_year,
               max(s.year) AS last_year
        ORDER BY occurrences DESC
        LIMIT 10
        """
        return SelectedTemplate(
            name="retirement_status_breakdown",
            cypher=cypher,
            params={"driverId": driver_id, "constructorId": constructor_id, "startYear": start_year,
                    "endYear": end_year, "nonStarterStatuses": NON_STARTER_STATUSES},
            scope_note="Breakdown of retirement causes across started races. A classified finish is 'Finished' or '+N Lap(s)'; entries that never started are excluded.",
        )

    raise ValueError(f"No Cypher template registered for intent '{intent}'.")


# ----------------------------------------------------------------------
# Strictly Pre-Race KG Context for Section 4.c (Prediction Explainer)
# ----------------------------------------------------------------------

def fetch_strictly_prerace_context(
    client: Neo4jClient,
    driver_id: int,
    constructor_id: Optional[int],
    circuit_id: Optional[int],
    race_date_iso: str,  # 'YYYY-MM-DD'
) -> Dict[str, Any]:
    """
    Retrieve supporting KG facts strictly BEFORE the scored race date (r.date < date($raceDate))
    so zero post-race information ever leaks into the prediction explanation.
    """
    facts: Dict[str, Any] = {}

    if circuit_id is not None:
        cypher_circuit = """
        MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId}),
              (res)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
        WHERE r.date < date($raceDate)
        RETURN d.forename + ' ' + d.surname AS driver,
               c.circuit_name AS circuit,
               count(res) AS prior_starts_at_circuit,
               sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS prior_wins_at_circuit,
               sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS prior_podiums_at_circuit,
               round(avg(res.positionOrder), 2) AS prior_avg_finish_at_circuit
        """
        res_c = client.run_template(
            "prerace_driver_circuit",
            cypher_circuit,
            {"driverId": driver_id, "circuitId": circuit_id, "raceDate": race_date_iso},
        )
        facts["driver_circuit_history"] = res_c.rows[0] if res_c.rows else None

    if constructor_id is not None:
        cypher_con = """
        MATCH (res:Result)-[:FOR_CONSTRUCTOR]->(con:Constructor {constructorId: $constructorId}),
              (res)-[:FOR_RACE]->(r:Race),
              (res)-[:HAS_STATUS]->(st:Status)
        WHERE r.date < date($raceDate)
        WITH con, r, st ORDER BY r.date DESC LIMIT 20
        WITH con, count(st) AS recent_entries,
             sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS finished
        RETURN con.constructor_name AS constructor,
               recent_entries AS last_20_entries,
               round(100.0 * finished / CASE WHEN recent_entries = 0 THEN 1 ELSE recent_entries END, 1) AS recent_finish_rate_pct
        """
        res_con = client.run_template(
            "prerace_constructor_reliability",
            cypher_con,
            {"constructorId": constructor_id, "raceDate": race_date_iso},
        )
        facts["constructor_recent_reliability"] = res_con.rows[0] if res_con.rows else None

    return facts