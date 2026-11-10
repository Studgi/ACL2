"""
Create_kg.py - build the Formula 1 Knowledge Graph in Neo4j.

Reads the nine CSV files that sit next to this script and creates the graph
described in the Milestone 2 schema: 51,113 nodes and 163,510 relationships.

The script is safe to re-run.  Every node is MERGEd on its unique identifier
and every relationship is MERGEd between nodes already matched by identifier,
so a second run updates in place rather than duplicating anything.

Connection settings come from config.txt in this same directory, read by key
(URI, USERNAME, PASSWORD and an optional DATABASE).  No database name is
hardcoded: when DATABASE is absent the server's default database is used.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

try:
    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError, ServiceUnavailable
except ImportError:  # pragma: no cover
    sys.exit("The neo4j driver is not installed.  Run:  pip install neo4j")


HERE = Path(__file__).resolve().parent
BATCH_SIZE = 5000

# The dataset writes an absent value as the two characters  \N  and leaves the
# q2/q3 cells simply empty.  Neither may ever become a property value: the
# property is left off the node instead.
MISSING = {"", "\\N", "NULL", "null", "NaN"}


# --------------------------------------------------------------- conversions

def _clean(value):
    """Return the trimmed text, or None if this cell means 'absent'."""
    if value is None:
        return None
    value = value.strip()
    return None if value in MISSING else value


def as_str(value):
    return _clean(value)


def as_int(value):
    text = _clean(value)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            return int(float(text))
        except ValueError:
            return None


def as_float(value):
    text = _clean(value)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def as_date(value):
    """'YYYY-MM-DD' -> datetime.date, which the driver stores as a Neo4j date."""
    text = _clean(value)
    if text is None:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def props(**values):
    """Build a property map with the absent entries dropped, never set to null."""
    return {key: value for key, value in values.items() if value is not None}


# ------------------------------------------------------------------- reading

def read_csv(name):
    path = HERE / name
    if not path.exists():
        sys.exit(f"Missing CSV file: {path}")
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with path.open(newline="", encoding=encoding) as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
    sys.exit(f"Could not decode {path}")


def read_config():
    """Read config.txt by key, so extra keys and any line order are fine."""
    path = HERE / "config.txt"
    if not path.exists():
        sys.exit(f"Missing configuration file: {path}")
    settings = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        settings[key.strip().upper()] = value.strip()
    for required in ("URI", "USERNAME", "PASSWORD"):
        if required not in settings:
            sys.exit(f"config.txt is missing the {required} entry")
    return settings


# ------------------------------------------------------------------- loading

CONSTRAINTS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]


def run_batches(session, cypher, rows, label):
    for start in range(0, len(rows), BATCH_SIZE):
        chunk = rows[start:start + BATCH_SIZE]
        session.execute_write(lambda tx, batch=chunk: tx.run(cypher, rows=batch).consume())
    print(f"  {label:<12}{len(rows):>7,} rows")


# Entity nodes ---------------------------------------------------------------

DRIVER_CYPHER = """
UNWIND $rows AS row
MERGE (n:Driver {driverId: row.driverId})
SET n += row.props
"""

CONSTRUCTOR_CYPHER = """
UNWIND $rows AS row
MERGE (n:Constructor {constructorId: row.constructorId})
SET n += row.props
"""

CIRCUIT_CYPHER = """
UNWIND $rows AS row
MERGE (n:Circuit {circuitId: row.circuitId})
SET n += row.props
"""

SEASON_CYPHER = """
UNWIND $rows AS row
MERGE (n:Season {year: row.year})
"""

STATUS_CYPHER = """
UNWIND $rows AS row
MERGE (n:Status {statusId: row.statusId})
SET n += row.props
"""

RACE_CYPHER = """
UNWIND $rows AS row
MERGE (n:Race {raceId: row.raceId})
SET n += row.props
WITH n, row
MATCH (c:Circuit {circuitId: row.circuitId})
MERGE (n)-[:AT_CIRCUIT]->(c)
WITH n, row
MATCH (s:Season {year: row.year})
MERGE (n)-[:IN_SEASON]->(s)
"""

# Fact nodes -----------------------------------------------------------------

RESULT_CYPHER = """
UNWIND $rows AS row
MERGE (n:Result {resultId: row.resultId})
SET n += row.props
WITH n, row
MATCH (r:Race {raceId: row.raceId})
MERGE (n)-[:FOR_RACE]->(r)
WITH n, row
MATCH (d:Driver {driverId: row.driverId})
MERGE (n)-[:BY_DRIVER]->(d)
WITH n, row
MATCH (c:Constructor {constructorId: row.constructorId})
MERGE (n)-[:FOR_CONSTRUCTOR]->(c)
WITH n, row
MATCH (s:Status {statusId: row.statusId})
MERGE (n)-[:HAS_STATUS]->(s)
"""

QUALIFYING_CYPHER = """
UNWIND $rows AS row
MERGE (n:Qualifying {qualifyId: row.qualifyId})
SET n += row.props
WITH n, row
MATCH (r:Race {raceId: row.raceId})
MERGE (n)-[:FOR_RACE]->(r)
WITH n, row
MATCH (d:Driver {driverId: row.driverId})
MERGE (n)-[:BY_DRIVER]->(d)
WITH n, row
MATCH (c:Constructor {constructorId: row.constructorId})
MERGE (n)-[:FOR_CONSTRUCTOR]->(c)
"""

PITSTOP_CYPHER = """
UNWIND $rows AS row
MERGE (n:PitStop {eventId: row.eventId})
SET n += row.props
WITH n, row
MATCH (r:Race {raceId: row.raceId})
MERGE (n)-[:FOR_RACE]->(r)
WITH n, row
MATCH (d:Driver {driverId: row.driverId})
MERGE (n)-[:BY_DRIVER]->(d)
"""


def build_drivers():
    return [
        {
            "driverId": as_int(row["driverId"]),
            "props": props(
                driverId=as_int(row["driverId"]),
                driverRef=as_str(row.get("driverRef")),
                number=as_int(row.get("number")),
                code=as_str(row.get("code")),
                forename=as_str(row.get("forename")),
                surname=as_str(row.get("surname")),
                dob=as_date(row.get("dob")),
                nationality=as_str(row.get("nationality")),
            ),
        }
        for row in read_csv("drivers.csv")
    ]


def build_constructors():
    return [
        {
            "constructorId": as_int(row["constructorId"]),
            "props": props(
                constructorId=as_int(row["constructorId"]),
                constructorRef=as_str(row.get("constructorRef")),
                constructor_name=as_str(row.get("name")),
                constructor_nationality=as_str(row.get("nationality")),
            ),
        }
        for row in read_csv("constructors.csv")
    ]


def build_circuits():
    return [
        {
            "circuitId": as_int(row["circuitId"]),
            "props": props(
                circuitId=as_int(row["circuitId"]),
                circuitRef=as_str(row.get("circuitRef")),
                circuit_name=as_str(row.get("name")),
                circuit_loc=as_str(row.get("location")),
                circuit_country=as_str(row.get("country")),
                lat=as_float(row.get("lat")),
                lng=as_float(row.get("lng")),
                alt=as_int(row.get("alt")),
            ),
        }
        for row in read_csv("circuits.csv")
    ]


def build_seasons():
    return [{"year": as_int(row["year"])} for row in read_csv("seasons.csv")]


def build_statuses():
    return [
        {
            "statusId": as_int(row["statusId"]),
            "props": props(
                statusId=as_int(row["statusId"]),
                status=as_str(row.get("status")),
            ),
        }
        for row in read_csv("status.csv")
    ]


def build_races():
    return [
        {
            "raceId": as_int(row["raceId"]),
            "circuitId": as_int(row["circuitId"]),
            "year": as_int(row["year"]),
            "props": props(
                raceId=as_int(row["raceId"]),
                year=as_int(row.get("year")),
                round=as_int(row.get("round")),
                name=as_str(row.get("name")),
                date=as_date(row.get("date")),
                time=as_str(row.get("time")),
            ),
        }
        for row in read_csv("races.csv")
    ]


def build_results():
    return [
        {
            "resultId": as_int(row["resultId"]),
            "raceId": as_int(row["raceId"]),
            "driverId": as_int(row["driverId"]),
            "constructorId": as_int(row["constructorId"]),
            "statusId": as_int(row["statusId"]),
            "props": props(
                resultId=as_int(row["resultId"]),
                number=as_int(row.get("number")),
                grid=as_int(row.get("grid")),
                position=as_int(row.get("position")),
                positionText=as_str(row.get("positionText")),
                positionOrder=as_int(row.get("positionOrder")),
                points=as_float(row.get("points")),
                laps=as_int(row.get("laps")),
                time=as_str(row.get("time")),
                milliseconds=as_int(row.get("milliseconds")),
                fastestLap=as_int(row.get("fastestLap")),
                rank=as_int(row.get("rank")),
                fastestLapTime=as_str(row.get("fastestLapTime")),
                fastestLapSpeed=as_float(row.get("fastestLapSpeed")),
            ),
        }
        for row in read_csv("results.csv")
    ]


def build_qualifying():
    return [
        {
            "qualifyId": as_int(row["qualifyId"]),
            "raceId": as_int(row["raceId"]),
            "driverId": as_int(row["driverId"]),
            "constructorId": as_int(row["constructorId"]),
            "props": props(
                qualifyId=as_int(row["qualifyId"]),
                number=as_int(row.get("number")),
                position=as_int(row.get("position")),
                q1=as_str(row.get("q1")),
                q2=as_str(row.get("q2")),
                q3=as_str(row.get("q3")),
            ),
        }
        for row in read_csv("qualifying.csv")
    ]


def build_pit_stops():
    rows = []
    for row in read_csv("pit_stops.csv"):
        race_id = as_int(row["raceId"])
        driver_id = as_int(row["driverId"])
        stop = as_int(row["stop"])
        rows.append(
            {
                "eventId": f"{race_id}:{driver_id}:{stop}",
                "raceId": race_id,
                "driverId": driver_id,
                "props": props(
                    eventId=f"{race_id}:{driver_id}:{stop}",
                    stop=stop,
                    lap=as_int(row.get("lap")),
                    time=as_str(row.get("time")),
                    duration=as_str(row.get("duration")),
                    milliseconds=as_int(row.get("milliseconds")),
                ),
            }
        )
    return rows


# -------------------------------------------------------------- verification

def verify(session, counts):
    """Compare what is in the graph with what the CSV files should have produced."""
    expected_nodes = {
        "Driver": counts["drivers"],
        "Constructor": counts["constructors"],
        "Circuit": counts["circuits"],
        "Season": counts["seasons"],
        "Status": counts["statuses"],
        "Race": counts["races"],
        "Result": counts["results"],
        "Qualifying": counts["qualifying"],
        "PitStop": counts["pit_stops"],
    }
    expected_rels = {
        "AT_CIRCUIT": counts["races"],
        "IN_SEASON": counts["races"],
        "FOR_RACE": counts["results"] + counts["qualifying"] + counts["pit_stops"],
        "BY_DRIVER": counts["results"] + counts["qualifying"] + counts["pit_stops"],
        "FOR_CONSTRUCTOR": counts["results"] + counts["qualifying"],
        "HAS_STATUS": counts["results"],
    }

    print("\nNodes")
    ok = True
    for label, expected in expected_nodes.items():
        actual = session.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
        flag = "ok" if actual == expected else "MISMATCH"
        ok &= actual == expected
        print(f"  {label:<14}{actual:>8,}  expected {expected:>8,}  {flag}")

    print("\nRelationships")
    for rel, expected in expected_rels.items():
        actual = session.run(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c").single()["c"]
        flag = "ok" if actual == expected else "MISMATCH"
        ok &= actual == expected
        print(f"  {rel:<16}{actual:>8,}  expected {expected:>8,}  {flag}")

    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print(f"\nTotal  {nodes:,} nodes and {rels:,} relationships")
    print(f"Brief  51,113 nodes and 163,510 relationships")
    if nodes == 51113 and rels == 163510:
        print("The graph matches the figures in the milestone brief.")
    elif ok:
        print("The graph matches these CSV files, but not the brief's figures - "
              "check that the dataset version is the expected one.")
    else:
        print("The graph does NOT match the CSV files; see the mismatches above.")


# -------------------------------------------------------------------- driver

def main():
    settings = read_config()
    database = settings.get("DATABASE") or None

    print("Reading CSV files")
    drivers = build_drivers()
    constructors = build_constructors()
    circuits = build_circuits()
    seasons = build_seasons()
    statuses = build_statuses()
    races = build_races()
    results = build_results()
    qualifying = build_qualifying()
    pit_stops = build_pit_stops()

    counts = {
        "drivers": len(drivers), "constructors": len(constructors),
        "circuits": len(circuits), "seasons": len(seasons),
        "statuses": len(statuses), "races": len(races),
        "results": len(results), "qualifying": len(qualifying),
        "pit_stops": len(pit_stops),
    }

    neo4j_driver = GraphDatabase.driver(
        settings["URI"], auth=(settings["USERNAME"], settings["PASSWORD"])
    )
    try:
        try:
            neo4j_driver.verify_connectivity()
        except AuthError:
            sys.exit(
                f"Neo4j rejected the credentials in config.txt "
                f"(URI {settings['URI']}, USERNAME {settings['USERNAME']}).  "
                f"Check the PASSWORD entry."
            )
        except ServiceUnavailable:
            sys.exit(
                f"Could not reach a Neo4j server at {settings['URI']}.  "
                f"Check that the server is running and that the URI is right."
            )

        with neo4j_driver.session(database=database) as session:
            print("\nCreating uniqueness constraints")
            for label, key in CONSTRAINTS:
                session.run(
                    f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS "
                    f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
                )

            # Parent nodes first: every fact node below MATCHes the entities it
            # links to, so those entities have to exist by the time it runs.
            print("\nLoading entity nodes")
            run_batches(session, DRIVER_CYPHER, drivers, "Driver")
            run_batches(session, CONSTRUCTOR_CYPHER, constructors, "Constructor")
            run_batches(session, CIRCUIT_CYPHER, circuits, "Circuit")
            run_batches(session, SEASON_CYPHER, seasons, "Season")
            run_batches(session, STATUS_CYPHER, statuses, "Status")
            run_batches(session, RACE_CYPHER, races, "Race")

            print("\nLoading fact nodes")
            run_batches(session, RESULT_CYPHER, results, "Result")
            run_batches(session, QUALIFYING_CYPHER, qualifying, "Qualifying")
            run_batches(session, PITSTOP_CYPHER, pit_stops, "PitStop")

            verify(session, counts)
    finally:
        neo4j_driver.close()


if __name__ == "__main__":
    main()
