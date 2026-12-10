# RAG Evaluation & Regression Testing Suite

A Python project for building and evaluating a Retrieval-Augmented Generation (RAG) system over course transcripts about LLM evaluation. It measures the retrieval, generation, end-to-end answer quality, safety, and operational behaviour of the same pipeline.

## What the project does

1. Loads WebVTT (`.vtt`) course-session transcripts from `data/`.
2. Splits transcript text into overlapping chunks and stores embeddings in Chroma.
3. Retrieves candidate chunks with FastEmbed, then reranks them with a cross-encoder.
4. Generates context-grounded answers with a Groq-hosted `openai/gpt-oss-20b` model.
5. Runs evaluation modules against golden datasets and records comparable run snapshots.

## Pipeline

```text
VTT transcripts
     |
     v
Text cleaning + chunking
     |
     v
FastEmbed (all-MiniLM-L6-v2) -> Chroma vector store
     |
     v
Similarity search (fetch_k candidates)
     |
     v
Cross-encoder reranking -> top_k context chunks
     |
     v
Groq answer generation
     |
     v
Evaluation modules -> metrics / JSON snapshot
```

## Evaluation coverage

The repository contains separate evaluation modules and datasets for:

- **Retriever:** contextual retrieval quality.
- **Generator:** answer quality against reference context.
- **RAG pipeline:** evaluates query, retrieved context, and generated answer together.
- **Application:** end-to-end answer evaluation.
- **Safety:** scope and other safety checks implemented by the safety module.
- **Operations:** latency, cost, and reliability checks implemented by the ops module.
- **Regression comparison:** compares saved baseline and candidate snapshots using the metric registry.

The exact metrics and test cases are defined in the corresponding files under `evals/` and `goldens/`. A complete suite run depends on valid provider credentials, available model quota, and successful execution of each evaluation stage.

## Tech stack

- Python 3.13+
- LangChain components
- FastEmbed — `sentence-transformers/all-MiniLM-L6-v2`
- ChromaDB
- Sentence Transformers — `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Groq API — `openai/gpt-oss-20b` generation
- DeepEval / GEval evaluation utilities
- python-dotenv
- LangSmith tracing hooks

## Repository layout

```text
.
├── data/                 # Source WebVTT course transcripts
├── src/
│   ├── retriever.py      # Transcript loading, embeddings, Chroma retrieval
│   ├── reranker.py       # Cross-encoder reranking
│   ├── generator.py      # Grounded Groq answer generation
│   ├── rag_pipeline.py   # Retrieval -> reranking -> generation
│   └── app.py            # Application entry point
├── evals/                # Component, pipeline, safety, ops and comparison tests
├── goldens/              # Reference datasets used by evaluations
├── baselines/            # Baseline/candidate snapshots (created by suite runs)
├── chroma_store/         # Local persisted Chroma index
├── pyproject.toml
├── uv.lock
└── README.md
```

## Requirements

- Python 3.13 or newer (as declared in `pyproject.toml`).
- A Groq API key for answer generation.
- Optional LangSmith credentials if you want tracing.
- Internet access on first run to download embedding and reranker model files.

## Setup

```bash
git clone https://github.com/furrysachin/RAG-Evals-Project.git
cd RAG-Evals-Project
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
pip install -e .
```

Or, if you use uv:

```bash
uv sync
```

Create a `.env` file in the repository root:

```env
GROQ_API_KEY=replace_with_your_key
# Optional tracing:
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=replace_with_your_key
LANGSMITH_PROJECT=rag-evals
```

Keep `.env` out of version control. Do not commit API keys.

## Run

Run a single pipeline smoke test:

```bash
python -m src.rag_pipeline
```

Run the complete evaluation orchestrator:

```bash
python -m evals.run_suite
```

Save a baseline snapshot:

```bash
python -m evals.run_suite --baseline
```

Run with a descriptive label or write to a custom output path:

```bash
python -m evals.run_suite --label "reranker configuration change"
python -m evals.run_suite --out baselines/experiment.json
```

The orchestrator constructs one RAG pipeline and injects it into the evaluation stages so the resulting snapshot represents one consistent pipeline instance. Provider rate limits or quota errors can interrupt a run; an interrupted run should not be treated as a completed full-suite result.

## Notes

- The vector index is persisted under `chroma_store/`. If you need to rebuild the index from the current transcript files, remove the local store and rerun the retriever/pipeline.
- The generator is deliberately instructed to answer only from retrieved course context and to state when the material is insufficient.
- Evaluation results are dependent on the golden dataset version, model/provider availability, and run configuration.

## Author

**Sachin Kumar**  
[GitHub](https://github.com/furrysachin) · [LinkedIn](https://www.linkedin.com/in/sachin-kumar-3476aa24a/)
