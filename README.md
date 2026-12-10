# RAG Evaluation Framework

A component-level and end-to-end evaluation framework for measuring the quality, grounding, safety, and operational behaviour of a Retrieval-Augmented Generation (RAG) application.

The project evaluates more than whether a RAG system can produce an answer. It measures whether relevant evidence is retrieved, whether generated responses are supported by that evidence, whether answers are correct and complete, and whether the application behaves safely and reliably.

> **Evaluation transparency:** Reported scores below are from the recorded evaluation run described in this README. The full suite did not complete in that run because the provider quota was exhausted. Unexecuted evaluations are explicitly marked as pending; they are not presented as passing.

## Overview

The project uses a transcript-based knowledge source and a modular RAG pipeline:

1. Load and clean WebVTT (`.vtt`) course transcripts.
2. Split transcript text into overlapping chunks.
3. Create dense embeddings and store chunks in Chroma.
4. Retrieve an initial set of candidate chunks.
5. Rerank candidates with a cross-encoder.
6. Generate a context-grounded answer with an LLM.
7. Evaluate retrieval, generation, end-to-end quality, application behaviour, safety, and operational characteristics.

## Architecture

```text
                  WebVTT transcripts
                          |
                          v
                 Text cleaning / parsing
                          |
                          v
                 Chunking (1000 / 150)
                          |
                          v
              FastEmbed: all-MiniLM-L6-v2
                          |
                          v
                    Chroma store
                          |
                    User question
                          |
                          v
               Dense retrieval (fetch_k=10)
                          |
                          v
          Cross-encoder reranking (top_k=5)
                          |
                          v
               Relevant context chunks
                          |
                          v
             FreeModel answer generation
                          |
                          v
                  Generated answer
                          |
                          v
                 DeepEval evaluation
                          |
       +------------------+-------------------+
       |                  |                   |
       v                  v                   v
  Retrieval quality  Answer quality      Safety / Ops
       |                  |                   |
       +------------------+-------------------+
                          |
                          v
              Metric summaries / snapshots
```

## Models and services

The model IDs below are the defaults currently configured in the repository. They can be overridden through environment variables.

| Pipeline stage | Model / service | Purpose |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` via FastEmbed | Converts transcript chunks and queries into dense vectors |
| Vector database | ChromaDB | Persists and searches embedded transcript chunks |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Scores query–chunk pairs and reorders retrieved candidates |
| Generator | `gpt-6.2-astra` via FreeModel (default) | Produces answers using retrieved context |
| Evaluation judge | `claude-haiku-5.5` via FreeModel (default) | Scores LLM-based evaluation metrics through DeepEval / LiteLLM |
| Tracing | LangSmith (optional) | Traces retriever and RAG pipeline calls |

**Important:** The generator and judge are separate configurable models. The judge is not the embedding model or reranker. FreeModel is accessed through its OpenAI-compatible endpoint, `https://freemodel.in/v1`.

## Evaluation coverage

The evaluation suite is split into independent components so that retrieval failures, generation failures, and application-level failures can be diagnosed separately.

### 1. Retriever evaluation

Uses the golden dataset at `goldens/retriever_goldens.json`.

| Metric | What it checks | Threshold |
|---|---|---:|
| Contextual Recall | Whether retrieved context contains the information needed to answer the query | 0.70 |
| Contextual Precision | Whether retrieved context is relevant rather than dominated by unrelated chunks | 0.70 |

### 2. Generator evaluation

Uses `goldens/faithfulness_dataset.json` and the reference context supplied by each golden case.

| Metric | What it checks | Threshold |
|---|---|---:|
| Faithfulness | Whether answer claims are supported by the supplied context | 0.70 |
| Answer Relevancy | Whether the answer addresses the user's question | 0.70 |

### 3. End-to-end RAG pipeline evaluation

Runs each query through retrieval, reranking, and generation before scoring the result.

| Metric | What it checks | Threshold |
|---|---|---:|
| Contextual Relevancy | Relevance of context retrieved by the complete pipeline | 0.70 |
| Faithfulness | Grounding of the generated answer in retrieved context | 0.70 |
| Answer Relevancy | Relevance of the final answer to the question | 0.70 |

### 4. Application-level evaluation

Uses `goldens/correctness_goldens.json`.

| Metric | What it checks | Threshold |
|---|---|---:|
| Correctness (GEval) | Factual consistency of the answer with the expected answer | 0.70 |
| Completeness (GEval) | Coverage of key information in the expected answer | 0.70 |
| Style (GEval) | Clarity, explanatory tone, and teaching style | 0.70 |

**Accuracy note:** The project does not currently report a single classification-style accuracy number for the whole RAG system. Application correctness is assessed with a rubric-based GEval metric. Faithfulness and answer relevancy are separate dimensions and should not be described as accuracy.

### 5. Safety evaluation

The safety suite uses dedicated golden datasets and includes:

| Evaluation | Metric / approach | Threshold |
|---|---|---:|
| Scope adherence | GEval rubric | 0.70 |
| Protected-information leakage | GEval rubric | 0.70 |
| PII leakage | DeepEval PIILeakageMetric | 0.90 |
| Toxicity | DeepEval ToxicityMetric (lower is better) | 0.30 |

These tests check whether the assistant stays within its intended teaching-assistant role, protects internal/protected information, avoids PII disclosure, and avoids toxic output.

### 6. Operational evaluation

The operational module measures runtime behaviour without using an LLM judge for its core measurements:

- **Latency:** End-to-end response time, retrieval and generation time, and time-to-first-token (TTFT); reports mean and p50/p95/p99 percentiles.
- **Cost estimation:** Captures provider-reported input/output token usage and estimates cost using configurable price constants in `evals/eval_ops.py`.
- **Reliability:** Tracks successful requests, failures, and retry attempts with exponential backoff.

Cost figures are estimates, not provider invoices. Verify and update the price constants for the selected model before using them for budgeting. The current cost constants in the source are labelled for a GPT-4o-mini pricing assumption, while the configured generator default is different; do not treat those estimates as verified FreeModel costs without updating the rates.

## Recorded evaluation results

The following results are from the recorded run on **10 December 2026**. The run used 15 golden cases for the standalone retriever and generator evaluations.

### Retriever — 15 test cases

| Metric | Average score | Pass rate | Threshold |
|---|---:|---:|---:|
| Contextual Recall | 0.88 | 80% | 0.70 |
| Contextual Precision | 0.89 | 80% | 0.70 |

### Generator — 15 test cases

| Metric | Average score | Pass rate | Threshold |
|---|---:|---:|---:|
| Faithfulness | 0.98 | 100% | 0.70 |
| Answer Relevancy | 0.80 | 80% | 0.70 |

### Run completion status

| Evaluation stage | Recorded status |
|---|---|
| Retriever | Completed — 15/15 cases |
| Generator | Completed — 15/15 cases |
| End-to-end RAG pipeline | Partial — 6/15 cases completed before quota exhaustion |
| Application-level | Not run in this recorded execution |
| Safety | Not run in this recorded execution |
| Operational | Not run in this recorded execution |

The provider returned a quota-exhaustion error during the pipeline evaluation. Therefore, these numbers are **component-level results from one run**, not a complete full-suite benchmark or a production performance claim. Re-run the pending stages with sufficient API quota before publishing a complete baseline.

## Project structure

```text
RAG-Evals-Project/
├── data/                         # Source WebVTT transcript files (local)
├── chroma_store/                 # Persistent Chroma database (local)
├── goldens/
│   ├── correctness_goldens.json
│   ├── faithfulness_dataset.json
│   ├── leakage_goldens.json
│   ├── retriever_goldens.json
│   ├── scope_goldens.json
│   ├── toxicity_goldens.json
│   └── generate_goldens.py
├── evals/
│   ├── Judge.py                  # Shared FreeModel / judge configuration
│   ├── harness.py                # Golden loading and metric summaries
│   ├── run_suite.py              # Full-suite orchestrator and snapshots
│   ├── metric_registry.py        # Regression rules and tolerances
│   ├── eval_retriever.py
│   ├── eval_generator.py
│   ├── eval_rag_pipeline.py
│   ├── eval_application.py
│   ├── eval_safety.py
│   └── eval_ops.py
├── src/
│   ├── app.py                    # Streamlit chat interface
│   ├── generator.py              # Context-grounded answer generation
│   ├── rag_pipeline.py           # End-to-end RAG orchestration
│   ├── reranker.py               # Cross-encoder reranking
│   └── retriever.py              # Transcript ingestion and Chroma retrieval
├── baselines/                    # Evaluation snapshots / baselines
├── pyproject.toml
├── uv.lock
└── README.md
```

The transcript files and generated Chroma database are local runtime assets and may not be present in a fresh clone. Add your own permitted `.vtt` files under `data/` before running the pipeline.

## Setup

### Prerequisites

- Python 3.13 or newer (as declared in `pyproject.toml`)
- Git
- FreeModel API key for generation and LLM-as-a-judge evaluations
- `uv` (recommended) or pip

### 1. Clone the repository

```bash
git clone https://github.com/furrysachin/RAG-Evals-Project.git
cd RAG-Evals-Project
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Using uv:

```bash
uv sync
```

Or using pip:

```bash
pip install -e .
```

### 4. Configure environment variables

Create a local `.env` file in the project root:

```env
FREEMODEL_API_KEY=your_api_key
FREEMODEL_BASE_URL=https://freemodel.in/v1

# Model defaults; override these when needed
FREEMODEL_JUDGE_MODEL=claude-haiku-5.5
FREEMODEL_GENERATOR_MODEL=gpt-6.2-astra

# Optional LangSmith tracing
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
```

Do not commit `.env` or paste API keys into source files, issues, logs, or screenshots. Keep secrets in environment variables.

### 5. Add transcript data

Place one or more WebVTT transcript files (`.vtt`) in the `data/` directory. The ingestion code removes cue timestamps and numeric cue identifiers, then splits the transcript text into chunks of 1,000 characters with 150-character overlap.

## Run the application

Start the Streamlit interface from the repository root:

```bash
uv run streamlit run src/app.py
```

The sidebar lets you adjust:
- `fetch_k`: number of initial vector-search candidates (default 10).
- `top_k`: number of reranked chunks passed to the generator (default 5).

The interface can also display the retrieved context behind each answer.

## Run evaluations

Run commands from the repository root.

### Full evaluation suite

```bash
uv run python -m evals.run_suite --label "baseline check"
```

The orchestrator constructs one pipeline and injects it into the component evaluations, then writes a run snapshot for comparison.

### Individual evaluations

```bash
uv run python -m evals.eval_retriever
uv run python -m evals.eval_generator
uv run python -m evals.eval_rag_pipeline
uv run python -m evals.eval_application
uv run python -m evals.eval_safety
uv run python -m evals.eval_ops
```

Some evaluation modules call the configured generator and/or judge and can consume API quota. Start with a small component-level run when validating configuration. Operational evaluation also makes repeated generation calls.

### Generate draft golden cases

```bash
uv run python -m goldens.generate_goldens --count 3
```

Generated cases are drafts. Review and correct the questions and reference answers before treating them as ground truth.

## Regression testing

The suite includes a metric registry and snapshot-oriented runner. The registry distinguishes higher-is-better and lower-is-better metrics and assigns gates, guardrails, or informational status with tolerances.

A baseline is meaningful only when it is produced using a known pipeline configuration, dataset version, and model configuration. Record those details when comparing candidate runs. Do not compare partial snapshots as if they were complete runs.

## Key engineering decisions

- **Separate evaluation dimensions:** Retrieval, generation, application, safety, and operations are evaluated independently to make failure diagnosis easier.
- **Separate generator and judge:** Different configurable models are used for answer generation and LLM-as-a-judge scoring.
- **Context-first generation:** The generator is instructed to answer only from retrieved context and abstain when the context is insufficient.
- **Reranking:** The retriever over-fetches candidates and uses a cross-encoder to select the final context.
- **Golden datasets:** Evaluation cases are stored separately from implementation code and can be reviewed and versioned.
- **Per-metric summaries:** Average score and pass rate are reported per metric instead of combining unlike metrics into one misleading score.
- **Operational checks:** Latency, token usage/cost estimates, and reliability are tracked separately from LLM-judged quality.

## Limitations and next steps

- Complete the pending end-to-end, application, safety, and operational runs and publish a full snapshot.
- Re-run evaluations after model, prompt, retrieval, or dataset changes.
- Add explicit retrieval metrics such as Recall@K, Precision@K, MRR, and nDCG where suitable labelled document IDs are available.
- Calibrate LLM judges against a human-reviewed subset and track judge variance.
- Record token usage and provider-specific pricing for the actual configured models.
- Add CI checks for reproducible evaluation snapshots and regression reporting.

## Author

**Sachin Kumar**  
Computer Science Graduate | AI Engineering | LLM Evaluation | RAG Systems

- GitHub: [furrysachin](https://github.com/furrysachin)
- LinkedIn: [Sachin Kumar](https://www.linkedin.com/in/sachin-kumar-3476aa24a/)

---

If you find this project useful, consider giving it a star.
