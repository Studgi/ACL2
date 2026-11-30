# Formula 1 End-to-End Graph-RAG & Podium Prediction Assistant (CSEN903 — Milestone 3)

## Overview & 4-Member Architecture
- **Member 1 (`src/nlu/`)**: Rule-based vs. Neural Embedding (`all-MiniLM-L6-v2` with min-score + margin) intent classifiers across 10 intents, CSV-backed entity extraction with compact aliases, and ambiguity/missing entity checks.
- **Member 2 (`src/graph/` & `src/prediction/`)**: Parameterised Neo4j Cypher templates (6+ new intents relative to Milestone 2, multi-hop and multi-entity) + Milestone 1 `HistGradientBoostingClassifier` podium predictor with live SHAP & LIME explainability.
- **Member 3 (`src/llm/`)**: 3-part (`Persona` / `Context` / `Task`) zero-shot & few-shot grounded prompts, multi-model comparison (Llama 3.3 70B, Llama 3.1 8B, Qwen 3 32B), and `"API connection error"` fallback.
- **Member 4 (`src/pipeline/` & `app.py`)**: Session entity/intent cache for follow-ups, JSONL turn logger, subgraph visualizer (drawing + node/edge tables + relationship statements), and two-view Streamlit UI.

## Milestone 2 Schema & Leakage-Safety Guarantees
1. **Graph Schema Unchanged**: No Milestone 2 node label (`Driver`, `Constructor`, `Circuit`, `Season`, `Status`, `Race`, `Result`, `Qualifying`, `PitStop`) or relationship (`AT_CIRCUIT`, `IN_SEASON`, `FOR_RACE`, `BY_DRIVER`, `FOR_CONSTRUCTOR`, `HAS_STATUS`) was renamed, removed, or extended.
2. **Pre-Race Feature Computation**: All 24 features are computed strictly from the Milestone 1 CSVs using the exact Milestone 1 cutoff rules (`positionText != 'F'`, Indianapolis 500 excluded, `grid == 0` mapped to `NaN` + indicator, `shift(1)` rolling 5-race form over `actually_started` races, backward `merge_asof` standings with `allow_exact_matches=False`, and within-race normalized `q1_gap_percent`). The trained model and `SimpleImputer + StandardScaler` pipeline are loaded from `artifacts/m1_podium_bundle.joblib` without retraining.
3. **Refused Questions**: Out-of-scope queries (non-F1 topics, salaries, weather, tyre compounds, or facts absent from the 1950–2024 Ergast KG) are refused without executing Cypher or displaying a retrieval trace, and out-of-range/missing manual prediction inputs are rejected without returning a probability.

## How to Run
1. `pip install -r requirements.txt`
2. Place `config.txt` (Neo4j `URI`, `USERNAME`, `PASSWORD`) and `.env` (`GROQ_API_KEY=...`) in the project root (both git-ignored).
3. Serialize the Milestone 1 model bundle once:
   `python train_and_save_m1.py`
4. Launch the Streamlit application:
   `streamlit run app.py`
5. Run evaluation & qualitative rubric scripts:
   `python -m evaluation.eval_intents`
   `python -m evaluation.eval_llms`