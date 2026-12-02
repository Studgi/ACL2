"""
A second, strictly held-out intent set.

`evaluation/eval_intents.py` was used to diagnose and repair the rule-based
classifier, so accuracy measured on it is an in-sample figure.  The questions
below were written afterwards and no classifier rule or seed phrasing was
changed in response to them, so they give an honest generalisation estimate.

3 questions per intent x 10 intents = 30 items.
"""
from __future__ import annotations

from typing import List, Tuple

HELDOUT_INTENT_SET: List[Tuple[str, str]] = [
    # driver_performance
    ("What is Jenson Button's tally of rostrum finishes?", "driver_performance"),
    ("Across his whole career, how many races did Webber win?", "driver_performance"),
    ("Typical finishing place for Hulkenberg around Interlagos?", "driver_performance"),
    # constructor_performance
    ("Was Brabham a dependable outfit through the 1970s?", "constructor_performance"),
    ("Tally up Benetton's victories in 1995.", "constructor_performance"),
    ("What sort of finishing record did Jordan manage at Spa?", "constructor_performance"),
    # head_to_head
    ("Across their shared seasons, did Hakkinen or Coulthard come out on top?", "head_to_head"),
    ("Set Piquet against Mansell during their Williams years.", "head_to_head"),
    ("Which of Button and Hamilton took the upper hand as McLaren teammates?", "head_to_head"),
    # race_circuit_facts
    ("Tell me the elevation and country of the Red Bull Ring.", "race_circuit_facts"),
    ("Who claimed victory at the 2014 Hungarian Grand Prix?", "race_circuit_facts"),
    ("Count the championship rounds Imola has staged.", "race_circuit_facts"),
    # qualifying_grid
    ("Tally Schumacher's front-row starts during 2004.", "qualifying_grid"),
    ("Who set the quickest time in Q3 at the 2022 Dutch Grand Prix?", "qualifying_grid"),
    ("Biggest climb from starting slot to chequered flag at Spa in 2020?", "qualifying_grid"),
    # pit_stops_strategy
    ("Typical number of trips to the pit lane for Perez during 2021?", "pit_stops_strategy"),
    ("Shortest time stationary in the box at the 2019 Brazilian Grand Prix?", "pit_stops_strategy"),
    ("How often did Vettel visit the pits at Monaco in 2018?", "pit_stops_strategy"),
    # season_history
    ("Name the line-up that represented Sauber during 2014.", "season_history"),
    ("Who sat atop the drivers' table at the close of 1998?", "season_history"),
    ("Which competitors swapped constructors going from 2016 into 2017?", "season_history"),
    # retirements_reliability
    ("How often was Massa classified as a non-finisher in 2009?", "retirements_reliability"),
    ("What brought the cars to a halt most often during 2011?", "retirements_reliability"),
    ("List everyone who failed to see the flag at the 2021 Belgian Grand Prix.", "retirements_reliability"),
    # podium_prediction
    ("Work out the odds of Gasly making the top three at Monza this weekend.", "podium_prediction"),
    ("Could Albon realistically end up on the rostrum from eighth on the grid?", "podium_prediction"),
    ("Score Tsunoda for a top-three finish at Suzuka.", "podium_prediction"),
    # out_of_scope
    ("Which helmet design did Senna wear in 1991?", "out_of_scope"),
    ("Recommend a good hotel near the Monaco paddock.", "out_of_scope"),
    ("How humid was it during the 2016 Malaysian Grand Prix?", "out_of_scope"),
]
