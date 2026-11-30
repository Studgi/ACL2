# evaluation/eval_intents.py
"""
Evaluates Rule-Based vs Neural Embedding intent classifiers on >=50 labelled
questions (>=5 per intent across all 10 intents, phrased differently from seed examples).
Prints accuracy and full confusion matrices for Section 6.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

from src.nlu.intent_classifiers import EmbeddingIntentClassifier, RuleBasedIntentClassifier
from src.nlu.intents import ALL_INTENTS

# 50 held-out evaluation questions (5 per intent across all 10 intents)
EVAL_INTENT_SET = [
    # 1. driver_performance (5)
    ("How many Grand Prix victories did Vettel achieve in 2013?", "driver_performance"),
    ("What is Raikkonen's mean finishing spot at Spa?", "driver_performance"),
    ("Total career points accumulated by Button?", "driver_performance"),
    ("How many times did Bottas stand on the rostrum in 2020?", "driver_performance"),
    ("Give me Sainz's race summary for 2023.", "driver_performance"),
    # 2. constructor_performance (5)
    ("What was Red Bull's finish rate between 2010 and 2013?", "constructor_performance"),
    ("Total championship points earned by Mercedes in 2016?", "constructor_performance"),
    ("How many races has McLaren won at Silverstone?", "constructor_performance"),
    ("How dependable was Renault from 2005 to 2009?", "constructor_performance"),
    ("Show Aston Martin's podium tally in 2023.", "constructor_performance"),
    # 3. head_to_head (5)
    ("Between Vettel and Webber at Red Bull, who beat the other more?", "head_to_head"),
    ("Prost vs Senna in shared Grand Prix starts.", "head_to_head"),
    ("Did Russell outscore Hamilton in 2022?", "head_to_head"),
    ("Who was quicker in qualifying, Gasly or Tsunoda?", "head_to_head"),
    ("Compare Massa and Alonso as Ferrari teammates.", "head_to_head"),
    # 4. race_circuit_facts (5)
    ("Which driver took victory at the 2020 Italian Grand Prix?", "race_circuit_facts"),
    ("In what city and country is Suzuka situated?", "race_circuit_facts"),
    ("How many championship events has Interlagos hosted?", "race_circuit_facts"),
    ("List the top three finishers of the 2018 British Grand Prix.", "race_circuit_facts"),
    ("Who clocked the fastest lap of the 2023 Austrian Grand Prix?", "race_circuit_facts"),
    # 5. qualifying_grid (5)
    ("Who climbed the most positions from their starting slot at Spa in 2022?", "qualifying_grid"),
    ("How many times did Senna start from P1?", "qualifying_grid"),
    ("Count Piastri's Q3 appearances during 2023.", "qualifying_grid"),
    ("Who topped qualifying for the 2021 French Grand Prix?", "qualifying_grid"),
    ("Average Saturday qualifying rank for Perez in 2023?", "qualifying_grid"),
    # 6. pit_stops_strategy (5)
    ("Which driver recorded the shortest pit lane stop at the 2022 Dutch Grand Prix?", "pit_stops_strategy"),
    ("On average, how many pit stops per race did Hamilton make in 2019?", "pit_stops_strategy"),
    ("Show all pit stops for Verstappen at the 2021 Hungarian Grand Prix.", "pit_stops_strategy"),
    ("Fastest pit stop ever recorded at Monza?", "pit_stops_strategy"),
    ("How long was Leclerc's pit stop in the 2023 Bahrain Grand Prix?", "pit_stops_strategy"),
    # 7. season_history (5)
    ("Which drivers switched constructors between 2022 and 2023?", "season_history"),
    ("Who finished first in points during the 2012 campaign?", "season_history"),
    ("List the drivers who drove for Williams in 2017.", "season_history"),
    ("How many Grand Prix rounds took place in 2019?", "season_history"),
    ("Top standings contenders in the 2007 season?", "season_history"),
    # 8. retirements_reliability (5)
    ("What were the top DNF causes across the 2021 season?", "retirements_reliability"),
    ("How many times did Alonso retire due to gearbox or engine issues?", "retirements_reliability"),
    ("Who retired from the 2022 British Grand Prix and why?", "retirements_reliability"),
    ("Breakdown of Red Bull mechanical failures between 2014 and 2018.", "retirements_reliability"),
    ("List Ricciardo's retirements in 2018.", "retirements_reliability"),
    # 9. podium_prediction (5)
    ("Predict Piastri at the 2024 Australian Grand Prix.", "podium_prediction"),
    ("What is Sainz's podium probability if he qualifies P2 at Monza?", "podium_prediction"),
    ("Will Alonso reach the podium at Monaco 2023?", "podium_prediction"),
    ("Forecast podium chances for Hamilton starting 5th.", "podium_prediction"),
    ("Run the podium model for Leclerc at Silverstone.", "podium_prediction"),
    # 10. out_of_scope (5)
    ("How much money does Max Verstappen earn per year?", "out_of_scope"),
    ("Did it rain during the 2023 Dutch Grand Prix?", "out_of_scope"),
    ("Who won the NBA finals in 2023?", "out_of_scope"),
    ("Which Pirelli tyre compound lasted longest in Jeddah?", "out_of_scope"),
    ("Explain how to invert a binary tree in C++.", "out_of_scope"),
]


def main() -> None:
    rule_clf = RuleBasedIntentClassifier()
    neural_clf = EmbeddingIntentClassifier()

    y_true = [label for _, label in EVAL_INTENT_SET]
    y_rule = [rule_clf.classify(q).intent for q, _ in EVAL_INTENT_SET]
    y_neural = []
    for q, _ in EVAL_INTENT_SET:
        res = neural_clf.classify(q)
        y_neural.append("uncertain" if res.needs_rephrase else res.intent)

    print(f"Total labelled evaluation items: {len(EVAL_INTENT_SET)} ({len(ALL_INTENTS)} intents x 5)")
    print(f"Rule-Based Accuracy      : {accuracy_score(y_true, y_rule):.2%}")
    print(f"Neural Embedding Accuracy: {accuracy_score(y_true, y_neural):.2%}\n")

    labels_with_unc = ALL_INTENTS + ["uncertain"]
    print("=== Rule-Based Confusion Matrix ===")
    cm_rule = pd.DataFrame(confusion_matrix(y_true, y_rule, labels=ALL_INTENTS), index=ALL_INTENTS, columns=ALL_INTENTS)
    print(cm_rule.to_string())

    print("\n=== Neural Embedding Confusion Matrix ===")
    cm_neural = pd.DataFrame(
        confusion_matrix(y_true, y_neural, labels=labels_with_unc),
        index=labels_with_unc,
        columns=labels_with_unc,
    )
    print(cm_neural.to_string())


if __name__ == "__main__":
    main()