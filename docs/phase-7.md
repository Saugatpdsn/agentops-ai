# Phase 7 - Evaluations

The evaluation subsystem scores recorded RAG and agent outputs without silently
inventing numbers. Every metric is labelled by how it was produced, and a
metric that cannot be computed is returned as `null` with an explanation.

## Metric methods

| Method | Source | Needs paid calls |
|---|---|---|
| `deterministic` | Local lexical and set-based scoring | No |
| `llm_judged` | Optional OpenRouter evaluation model | Yes, opt-in |
| `ragas` | Optional Ragas package using the same OpenRouter model | Yes, opt-in |

Deterministic metrics are intentionally conservative proxies. They are useful
for regression testing and never claim to be semantic judges:

| Metric | What it measures |
|---|---|
| `faithfulness` | Share of answer tokens supported by retrieved contexts |
| `answer_relevancy` | Share of question terms present in the answer |
| `context_precision` | Share of retrieved contexts overlapping the question or ground truth |
| `context_recall` | Share of ground-truth terms present in retrieved contexts |
| `citation_accuracy` | F1 over expected/actual citation markers, or validity of generated markers |
| `tool_selection_accuracy` | F1 over expected/actual MCP tool names |
| `retrieval_quality` | Ground-truth coverage of contexts, or question overlap when no ground truth exists |
| `response_latency` | Observed end-to-end latency in milliseconds (not a 0-1 quality score) |

The composite score averages only the available quality metrics. Latency is
reported separately and is not part of the composite.

## Behaviour guarantees

- Missing ground truth leaves `context_recall` unavailable; it is never `0`.
- A failed case is preserved with its error and warning list.
- The LLM judge records its model name and latency on every metric it replaces.
- `EVALUATIONS_RAGAS_ENABLED=true` without the optional Ragas package produces
  a warning and keeps deterministic metrics.
- A judge or Ragas failure degrades to deterministic metrics with a warning.
- Evaluation history is append-only; there is no delete endpoint for runs.
- Offline tests never call a paid provider.

## API

All routes are under `/api/v1/evaluations`:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/run` | Score one ad-hoc case |
| `POST` | `/run-batch` | Score a dataset or an explicit case list |
| `GET` | `/results` | List run summaries (`limit`, `kind`, `dataset_id`, `model`, `prompt_version`) |
| `GET` | `/results/{run_id}` | Full run with case-level metrics |
| `GET` | `/metrics` | Aggregated metrics for a recent window |
| `GET` | `/comparison` | Latest batch runs for one dataset (model/prompt comparison) |
| `GET` | `/datasets` | List datasets |
| `POST` | `/datasets` | Create a dataset |
| `GET` | `/datasets/{dataset_id}` | Dataset detail with cases |
| `DELETE` | `/datasets/{dataset_id}` | Delete a dataset |

Datasets are JSON files under `EVALUATIONS_DATA_DIR`. Run history uses memory
by default, or SQLAlchemy when `DATABASE_URL` is set. Persistent history keeps
the full run payload and indexed case rows for querying.

## Regression testing

A batch run compares itself with the most recent run that shares the same
dataset, model, and prompt version. Changes beyond
`EVALUATIONS_REGRESSION_THRESHOLD` are labelled `regressed` or `improved`;
missing baseline values are labelled `insufficient_data` instead of failing the
request.

## Configuration

```dotenv
EVALUATIONS_ENABLED=true
EVALUATIONS_LLM_JUDGE_DEFAULT=false
EVALUATIONS_RAGAS_ENABLED=false
EVALUATIONS_DATA_DIR=./data/evaluations
EVALUATIONS_MAX_BATCH_SIZE=100
EVALUATIONS_MAX_HISTORY=1000
EVALUATIONS_REGRESSION_THRESHOLD=0.05
EVALUATIONS_PASS_THRESHOLD=0.5

# Optional judge/Ragas model
OPENROUTER_API_KEY=
OPENROUTER_EVALUATION_MODEL=
```

Install the optional Ragas adapter with:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[eval]"
```

Ragas runs only the LLM-based faithfulness, context precision, and context
recall metrics. Answer relevancy remains deterministic or judge-scored because
it normally requires a separate embedding model.
