# src/nlu/intents.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class IntentSpec:
    name: str
    description: str
    hops: int
    required_entity_groups: List[List[str]]  # Any group satisfied = valid; [] = none required
    example_phrasings: List[str]             # Seed phrasings for neural embeddings


INTENT_SPECS: Dict[str, IntentSpec] = {
    "driver_performance": IntentSpec(
        name="driver_performance",
        description="Driver points, wins, podiums, or average finish in a season, career, or at a circuit.",
        hops=2,
        required_entity_groups=[["driver"]],
        example_phrasings=[
            "How many podiums did Leclerc get in 2022?",
            "How many wins did Hamilton have at Silverstone before 2020?",
            "What was Verstappen's average finish at Monaco?",
            "How many points and wins did Alonso score in his career?",
            "Show Norris's results in the 2023 season.",
        ],
    ),
    "constructor_performance": IntentSpec(
        name="constructor_performance",
        description="Constructor season points, wins, podiums, and finish reliability over a period.",
        hops=2,
        required_entity_groups=[["constructor"]],
        example_phrasings=[
            "How reliable was Williams between 2014 and 2021?",
            "How many points did Ferrari score in 2022?",
            "How many wins did Red Bull achieve in 2023?",
            "What is McLaren's record at Monza?",
            "How many races did Mercedes finish between 2015 and 2020?",
        ],
    ),
    "head_to_head": IntentSpec(
        name="head_to_head",
        description="Head-to-head comparison between two drivers in shared races or as teammates.",
        hops=2,
        required_entity_groups=[["driver", "driver2"]],
        example_phrasings=[
            "Who finished ahead more often, Norris or Ricciardo at McLaren?",
            "Compare Hamilton and Rosberg head to head.",
            "Verstappen versus Perez in 2023.",
            "Who outqualified whom more often, Leclerc or Sainz?",
            "Head to head points between Alonso and Ocon.",
        ],
    ),
    "race_circuit_facts": IntentSpec(
        name="race_circuit_facts",
        description="Race winner and podium, races hosted at a circuit, circuit location/country, and fastest lap.",
        hops=2,
        required_entity_groups=[["race"], ["circuit"], ["season", "circuit"]],
        example_phrasings=[
            "Who won the 2019 German Grand Prix?",
            "Where is the Spa-Francorchamps circuit located?",
            "How many Formula 1 races have been held at Monza?",
            "Who stood on the podium at the 2021 Italian Grand Prix?",
            "Which driver set the fastest lap at the 2022 Bahrain Grand Prix?",
        ],
    ),
    "qualifying_grid": IntentSpec(
        name="qualifying_grid",
        description="Pole positions, biggest grid-to-finish gains, Q3 appearances, and qualifying results.",
        hops=2,
        required_entity_groups=[["driver"], ["race"], ["circuit"], ["season"]],
        example_phrasings=[
            "Which driver gained the most places from the grid at Monza in 2021?",
            "How many pole positions did Hamilton take in 2020?",
            "How many Q3 appearances did Russell have in 2022?",
            "Who qualified on pole for the 2023 Monaco Grand Prix?",
            "What was Leclerc's average qualifying position in 2022?",
        ],
    ),
    "pit_stops_strategy": IntentSpec(
        name="pit_stops_strategy",
        description="Fastest pit stops in a race, average pit stops per driver, total stops in a race, and shortest stop at a circuit.",
        hops=2,
        required_entity_groups=[["race"], ["driver"], ["circuit"]],
        example_phrasings=[
            "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
            "What is Verstappen's average number of pit stops per race in 2022?",
            "How many pit stops did Hamilton make at the 2021 British Grand Prix?",
            "Which driver had the quickest pit stop at Silverstone?",
            "Show the pit stop strategy for Norris in 2023.",
        ],
    ),
    "season_history": IntentSpec(
        name="season_history",
        description="Season championship points leader, drivers competing in a season, team changes between seasons, and race calendar.",
        hops=2,
        required_entity_groups=[["season"], ["year_range"]],
        example_phrasings=[
            "Which drivers changed teams between 2020 and 2021?",
            "Who led the championship points in 2021?",
            "Which drivers raced for Ferrari in 2019?",
            "How many races were in the 2023 Formula 1 season?",
            "Who were the top 5 drivers in the 2018 standings?",
        ],
    ),
    "retirements_reliability": IntentSpec(
        name="retirements_reliability",
        description="DNF and retirement causes by status, driver retirements, constructor mechanical failures, and race attritions.",
        hops=3,
        required_entity_groups=[["driver"], ["constructor"], ["race"], ["season"]],
        example_phrasings=[
            "What were the most common retirement reasons in 2022?",
            "How many times did Leclerc retire with an engine failure?",
            "Which drivers did not finish the 2023 Australian Grand Prix?",
            "What caused most of Ferrari's DNFs between 2018 and 2023?",
            "List Verstappen's retirements and their statuses.",
        ],
    ),
    "podium_prediction": IntentSpec(
        name="podium_prediction",
        description="Predict whether a driver will finish on the podium for a race using the Milestone 1 ML model.",
        hops=0,
        required_entity_groups=[["driver"]],
        example_phrasings=[
            "Predict Norris at the 2024 Miami Grand Prix.",
            "Will Hamilton finish on the podium at Silverstone 2023?",
            "What are Verstappen's podium chances if he starts P4?",
            "Run podium prediction for Leclerc starting on pole.",
            "Estimate podium probability for Russell at Monaco.",
        ],
    ),
    "out_of_scope": IntentSpec(
        name="out_of_scope",
        description="Questions outside Formula 1 or requiring data absent from the knowledge graph (salaries, weather, gossip, future 2026+ news, tyre compounds).",
        hops=0,
        required_entity_groups=[],
        example_phrasings=[
            "What is Lewis Hamilton's salary in 2024?",
            "What was the weather like during the 2021 Belgian Grand Prix?",
            "Who won the 2022 FIFA World Cup?",
            "Which tyre compound did Verstappen use on lap 30?",
            "Write me a Python script to sort a list.",
        ],
    ),
}

ALL_INTENTS = list(INTENT_SPECS.keys())
IN_DOMAIN_KG_INTENTS = [
    k for k in ALL_INTENTS if k not in {"podium_prediction", "out_of_scope"}
]