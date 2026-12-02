# Formula 1 End-to-End Graph-RAG & Podium Prediction Assistant (Milestone 3)

A Streamlit assistant that answers Formula 1 questions by retrieving from the **unchanged
Milestone 2 Neo4j knowledge graph** and letting a language model phrase only what was
retrieved, plus a second path that runs the **saved Milestone 1 podium model** and explains
its prediction from live SHAP/LIME output.

**The language model never writes Cypher and never supplies a fact.** The graph and the
model supply the facts; the language model supplies the prose.

The full analytical report is **[`report/report.pdf`](report/report.pdf)** (8 pages),
built from `report/report.tex`.

---

## Architecture by component

| Component | Location | What it does |
|---|---|---|
| **1a/1b Preprocessing** | `src/nlu/` | Rule-based **and** neural (`all-MiniLM-L6-v2`) intent classifiers over 10 intents; CSV-backed entity extraction with compact aliases, ambiguity and missing-entity checks |
| **2 Graph retrieval** | `src/graph/` | ~17 parameterised Cypher templates routed by intent; every one ends in an aggregation or `LIMIT` |
| **3 LLM layer** | `src/llm/` | Persona/Context/Task prompt, zero-shot and few-shot, four models compared, `"API connection error"` fallback |
| **4 Prediction** | `src/prediction/` | Milestone 1 feature builder + saved model bundle + SHAP and LIME |
| **5 Session & UI** | `src/pipeline/`, `app.py` | Entity/intent cache for follow-ups, JSONL turn log, subgraph view, two-view Streamlit app |
| **Evaluation** | `evaluation/` | Intent accuracy + confusion matrices, LLM comparison, qualitative rubric sheet |

![architecture](report/figures/architecture.png)

## Guarantees the brief asks for

**1. The graph schema is unchanged.** No Milestone 2 node label (`Driver`, `Constructor`,
`Circuit`, `Season`, `Status`, `Race`, `Result`, `Qualifying`, `PitStop`) or relationship
type (`AT_CIRCUIT`, `IN_SEASON`, `FOR_RACE`, `BY_DRIVER`, `FOR_CONSTRUCTOR`, `HAS_STATUS`)
was renamed, removed or extended. The graph holds **51,113 nodes** and **163,510
relationships**.

**2. How the pre-race features are computed.** Championship standings are deliberately
*not* in the Milestone 2 schema, so the graph is **not** extended for them. All 24 features
are recomputed from the Milestone 1 CSVs under the Milestone 1 leakage rules:

- `shift(1)` before every rolling 5-race form window, over **started** races only
- backward `merge_asof` with `allow_exact_matches=False` for standings, so the standings
  row dated on race day (the post-race one) can never be read
- `grid == 0` mapped to missing plus an indicator; `positionText == 'F'` rows excluded
- `q1_gap_percent` normalised within the race

The model, its `SimpleImputer + StandardScaler` pipeline, the explainer background and the
**Milestone 1 threshold of 0.809** are loaded from `artifacts/m1_podium_bundle.joblib`.
**Nothing is refit inside the application.**

**3. Which questions are refused.** Anything outside Formula 1, and anything the graph
cannot answer — salaries, weather, tyre compounds, helmet designs, paddock gossip, lap-level
telemetry. Refusals execute no Cypher and show no retrieval trace. Manual prediction inputs
that are missing or out of range are rejected without returning a probability. A name that
matches more than one driver (for example *Verstappen* → Jos and Max) produces a
clarifying question rather than a guess.

## What is deployed, and why

| Choice | Deployed | Reason (measured; see the report) |
|---|---|---|
| Intent classifier | **Rule-based** | 43% vs 37% held-out accuracy, deterministic, and it refuses all out-of-scope questions where the calibrated neural one does not |
| Language model | **Qwen 3.8 27B** | 1.00 correctness, 0.96 faithfulness, fastest, ~⅓ the output tokens |
| Prompting | **Zero-shot** | Few-shot *reduced* faithfulness for 3 of 4 models and cost ~50% more input tokens |

Models compared: GPT-OSS 120B, GPT-OSS 20B, Qwen 3.8 27B, ALLaM 2 7B — three families and
four sizes, all on Groq's free tier.

## Running it

```bash
pip install -r requirements.txt
```

**Neo4j.** Load the Milestone 2 graph first (`Create_kg.py` from Milestone 2). A local
instance via Docker:

```bash
docker run -d --name f1-kg -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password neo4j:5.26
```

**Credentials** — both files are git-ignored and must be created locally:

- `config.txt` — `URI=`, `USERNAME=`, `PASSWORD=` (an optional `DATABASE=` is honoured)
- `.env` — `GROQ_API_KEY=...` (free key from <https://console.groq.com>)

Without a key the app still runs: every answer falls back to a direct reading of the
retrieved rows and reports `"API connection error"`.

**CSVs.** The nine Milestone 2 CSVs plus `driver_standings.csv` and
`constructor_standings.csv` are read from `data/`, this directory, or the repository root —
whichever has them first.

```bash
python train_and_save_m1.py        # serialise the Milestone 1 bundle (run once)
streamlit run app.py               # launch the assistant
```

**Evaluation and report:**

```bash
python -m evaluation.eval_intents  # accuracy + confusion matrices, both classifiers
python -m evaluation.eval_llms     # 4-model comparison, zero vs few-shot, rubric sheet
python report/make_architecture.py # regenerate the architecture diagram
cd report && pdflatex report.tex   # rebuild the PDF
```

## Test sets

- **50** labelled intent questions (5 per intent) in `evaluation/eval_intents.py`
- **30** strictly held-out intent questions in `evaluation/heldout_intents.py`, written
  after all tuning stopped — these give the honest accuracy
- **32** question-answering items in `evaluation/eval_llms.py`, covering ambiguous names,
  follow-ups, out-of-scope questions and empty results; gold facts are whatever the correct
  template returns at evaluation time, never hand-written
- **6** driver-and-race explanation cases, with predicted podiums and non-podiums
