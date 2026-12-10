# Formula 1 End-to-End Graph-RAG & Podium Prediction Assistant (Milestone 3)

A Streamlit assistant styled in a crisp **retro Swiss-technical / vintage telemetry**
interface that answers Formula 1 questions by retrieving from the **unchanged
Milestone 2 Neo4j knowledge graph** and letting a language model phrase only what was
retrieved, plus a second view that runs the **saved Milestone 1 podium model** and explains
its prediction from live SHAP and LIME output.

**The language model never writes Cypher and never supplies a fact.** The graph and the
model supply the facts; the language model supplies the prose.

The full analytical report is **[`report/report.pdf`](report/report.pdf)**, built from
`report/report.tex`.

---

## Architecture by component

| Component | Location | What it does |
|---|---|---|
| **1a/1b Preprocessing** | `src/nlu/` | Three intent classifiers over 10 intents: rule-based, neural embeddings (`all-MiniLM-L6-v2` and `all-mpnet-base-v2`, `top_k=2` cosine mean over 10 seed phrasings/intent), and prompted LLM (`LLMIntentClassifier` using `qwen/qwen3.8-27b`); CSV-backed entity extraction with aliases, decade ranges, ambiguity and missing-entity checks |
| **2 Graph retrieval** | `src/graph/` | ~17 parameterised Cypher templates routed by intent; every one ends in an aggregation or `LIMIT`; read-only Milestone 2 schema integrity check |
| **3 LLM layer** | `src/llm/` | Persona/Context/Task prompt, zero-shot and few-shot, four Groq models compared, `"API connection error"` structured fallback for both Chat and Prediction views |
| **4 Prediction & XAI** | `src/prediction/` | Milestone 1 feature builder + strict validation (range, type, cross-field checks) + saved model bundle (`joblib.load`, cached lookup table) + live SHAP & LIME plots with cross-method consensus |
| **5 Session & Telemetry UI** | `src/pipeline/`, `app.py`, `.streamlit/config.toml` | Retro monochrome telemetry theme, entity/intent session cache, schematic pipeline stepper, side-by-side model agreement strip, monochrome subgraph view with legend/properties, demo buttons, presets, what-if delta, pre-race leakage audit stamp, JSONL turn log inspector |
| **Evaluation & Tests** | `evaluation/`, `tests/` | Intent accuracy + confusion matrices (50-Q tuning & 30-Q held-out, `--compare-models`), LLM benchmark & 40-item qualitative rubric sheet (`--qual-sheet`, `--dry-run`, `--qual-csv`), offline `pytest` suite (`tests/test_milestone3.py`) & live Groq check (`tests/test_live_groq.py`) |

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

**2a. How prediction defaults are chosen.** When the chat routes a message to the
prediction view, each field is filled in one of two ways, and every defaulted field is
shown **in gray**:

- **Real pre-race values** when the driver and race exist in the dataset. These obey the
  Milestone 1 leakage rules above, so only information available before the race is used —
  never the result being predicted.
- **The Milestone 1 training median** for anything else (a hypothetical driver-race pair,
  a future race, or a blank manual form). Medians come from `train_medians` inside the
  saved bundle, computed on training rows only.

A feature that legitimately **does not exist** is left blank rather than defaulted, and is
marked with its missingness flag: qualifying fields before 1994, `reached_q2`/`reached_q3`
before the 2006 knockout format, and standings at a season opener. The form's help text
says so for each field. A blank field is accepted **only** when its flag is set; otherwise
it is refused and no probability is returned.

**2c. Valid ranges on the manual form.** Each field's bounds start from the min–max
observed in the **2003–2024 Milestone 1 modelling data** — the window the model was
trained, validated and tested on — and are then checked against what the feature *means*,
because an observed extreme is not automatically a valid one:

- rates (`driver_form_podium_rate`, `constructor_form_podium_rate`) are clamped to **0–1**
  regardless of the data, since a share cannot leave that interval
- counts and ranks (`driver_career_starts`, `round`, `field_size`, standings ranks) have a
  **non-negative** lower bound
- grid and qualifying positions are capped at **34**, above the largest field in the window
- booleans are strictly **0/1**

The extremes were inspected rather than trusted: Milestone 1 had already found and handled
one implausible 1995 qualifying lap, which is why `q1_gap_percent` is bounded at 0–100 %
rather than at the raw observed maximum.

**2d. Two definitions the answers depend on.**

- **Pole position = fastest in qualifying (P1 in a `Qualifying` node), not first on the
  grid.** The grid can differ because of penalties, and on 2021–22 sprint weekends the
  sprint set the grid — and sprints are not in the Milestone 2 graph, so crediting grid P1
  would report a result the graph cannot show or explain.
- **A DNF is any *started* race entry that is not classified.** Classified means status
  `Finished` or a lapped `+N Lap(s)`. Entries that never started — `Did not qualify`,
  `Did not prequalify`, `Withdrew`, `107% Rule` — are excluded from both the numerator and
  the denominator, since they are neither a finish nor a retirement. Anything else,
  including `Disqualified` and `Not classified`, counts as a DNF, so a status we have not
  enumerated can never pass through silently. The list lives in one constant,
  `NON_STARTER_STATUSES`, used by the reliability template and both retirement templates.

Both definitions are repeated in the `scope_note` of the affected templates, so the
grounded answer states them to the user.

**2b. Races the model has already seen.** Any driver and race can be scored, including
historical ones, but the prediction view shows a warning when the race falls inside the
Milestone 1 **training** period (≤ 2015) or **validation** period (2016–2021), because the
model either fitted on that result or used it to choose the model and threshold. Only
2022–2024 races are a genuinely unseen test.

**3. Which questions are refused.** Anything outside Formula 1, and anything the graph
cannot answer — salaries, weather, tyre compounds, helmet designs, paddock gossip, lap-level
telemetry. Refusals execute no Cypher and show no retrieval trace, while preserving the
session entity cache. Empty Cypher results return a deterministic no-data message without
calling the LLM. Manual prediction inputs that are missing, out of range, or logically
inconsistent (`grid_position > field_size`, `reached_q3 = 1` with `reached_q2 = 0`, etc.)
are rejected without returning a probability.

## What is deployed, and why

| Choice | Deployed | Reason (measured; see the report) |
|---|---|---|
| Intent classifier | **`LLMIntentClassifier` (`qwen/qwen3.8-27b`)** | Default when `GROQ_API_KEY` is configured (automatic offline fallback to `RuleBasedIntentClassifier`): **96.0%** tuning / **96.7%** held-out accuracy and **3/3** unseen OOD refusal |
| Language model | **Qwen 3.8 27B** | Joint-best **0.88** zero-shot correctness, best **0.88** strict faithfulness (`0.96` numeric-only), **0.917** explanation fidelity, and fewer than half the output tokens (`70` vs. `157–214`) |
| Prompting | **Zero-shot** | Few-shot added ~50% input tokens (`522–600 → 789–928`), lowered Qwen faithfulness (`0.88 → 0.84`), and dropped GPT-OSS 120B correctness (`0.80 → 0.68`) |

Models compared: GPT-OSS 120B, GPT-OSS 20B, Qwen 3.8 27B, ALLaM 2 7B — three families and
four sizes, all on Groq's free tier.

## Running it (Python 3.12 `.venv`)

Use the project's **Python 3.12** virtual environment inside `f1-graph-rag/` (`.venv\Scripts\python.exe`
on Windows):

```powershell
cd f1-graph-rag
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Neo4j.** Load the Milestone 2 graph first (`Create_kg.py` from Milestone 2). A local
instance via Docker:

```bash
docker run -d --name f1-kg -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password neo4j:5.26
```

**Credentials** — both files are git-ignored and must be created locally:

- `config.txt` (in `f1-graph-rag/` or repository root) — `URI=`, `USERNAME=`, `PASSWORD=` (optional `DATABASE=`)
- `f1-graph-rag/.env` — `GROQ_API_KEY=...` (free key from <https://console.groq.com>)

Without a key the app still runs: both Chat View and Prediction View fall back cleanly to
a direct reading of the retrieved rows / prediction + SHAP summary and report strictly
`"API connection error"`.

**CSVs.** The nine Milestone 2 CSVs plus `driver_standings.csv` and
`constructor_standings.csv` are read from `data/`, `f1-graph-rag/`, or the repository root —
whichever has them first.

```powershell
# 1. Serialise the Milestone 1 model bundle + precomputed lookup cache (run once)
.\.venv\Scripts\python.exe train_and_save_m1.py

# 2. Launch the retro telemetry Streamlit assistant
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Evaluation, Tests & Report

```powershell
# Offline automated unit tests (no Neo4j or Groq key needed)
.\.venv\Scripts\python.exe -m pytest tests/test_milestone3.py -v

# Live Groq API & secret-hygiene verification (requires f1-graph-rag/.env)
.\.venv\Scripts\python.exe tests/test_live_groq.py

# Intent evaluation: 50-Q tuning & 30-Q held-out confusion matrices (rules, embeddings, & live LLM)
.\.venv\Scripts\python.exe -m evaluation.eval_intents --include-llm --compare-models

# LLM benchmark (default: rule classifier, polite 2.0s Groq pacing + 429 retry)
.\.venv\Scripts\python.exe -m evaluation.eval_llms

# 40-item qualitative rubric sheet & two-rater aggregation (4 distinct questions x 10 intents)
.\.venv\Scripts\python.exe -m evaluation.eval_llms --qual-sheet --qual-csv evaluation/results/qual_sheet.csv
.\.venv\Scripts\python.exe -m evaluation.eval_llms --qual-sheet --dry-run --qual-csv evaluation/results/qual_sheet_template.csv
.\.venv\Scripts\python.exe -m evaluation.aggregate_qual

# Regenerate the monochrome schematic architecture diagram & rebuild PDF
.\.venv\Scripts\python.exe report/make_architecture.py
cd report; pdflatex report.tex; pdflatex report.tex
```

## Test sets

- **50** labelled intent questions (5 per intent) in `evaluation/eval_intents.py`
- **30** strictly held-out intent questions in `evaluation/heldout_intents.py`, written
  after all tuning stopped — never tuned against
- **32** question-answering items in `evaluation/eval_llms.py`, covering ambiguous names,
  follow-ups, out-of-scope questions and empty results; gold facts are whatever the correct
  template returns at evaluation time, never hand-written
- **6** driver-and-race explanation cases, with predicted podiums and non-podiums
- **40** qualitative rubric items (4 distinct questions × 10 intents) with side-by-side
  model outputs and hand-scoring columns for two raters
