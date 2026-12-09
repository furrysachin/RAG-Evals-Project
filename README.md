# RAG Evaluation Suite

A comprehensive evaluation framework for measuring the quality, reliability, and safety of Retrieval-Augmented Generation (RAG) pipelines.

This project evaluates a RAG system across multiple dimensions, including retrieval performance, answer quality, faithfulness, contextual relevance, completeness, and safety.

The goal is to move beyond checking whether a RAG pipeline generates an answer and systematically measure whether that answer is accurate, relevant, grounded in retrieved context, and safe.

## Key Features

- **RAG Pipeline:** Modular retrieval, reranking, and answer generation.
- **Golden Datasets:** Reference datasets for evaluating different RAG quality dimensions.
- **LLM-based Evaluation:** Uses DeepEval and GEval for model-based quality assessment.
- **Correctness Evaluation:** Compares generated answers against expected answers.
- **Completeness Evaluation:** Measures coverage of important information.
- **Faithfulness Evaluation:** Checks whether generated answers are supported by retrieved context.
- **Retriever Evaluation:** Evaluates retrieval quality using reference datasets.
- **Contextual Relevance:** Measures the relevance of retrieved context to user queries.
- **Safety Evaluation:** Includes datasets for toxicity, leakage, and scope-related evaluation.

## Architecture

```text
                  User Query
                      |
                      v
                RAG Pipeline
                      |
             +--------+--------+
             |                 |
             v                 v
          Retriever         Golden Dataset
             |
             v
          Reranker
             |
             v
          Context
             |
             v
          Generator
             |
             v
        Generated Answer
             |
             v
       Evaluation Harness
             |
     +-------+--------+
     |       |        |
     v       v        v
  Retrieval Quality  Answer Quality
     |       |        |
     +-------+--------+
             |
             v
       Evaluation Report
```

## Evaluation Dimensions

| Evaluation | Purpose |
|---|---|
| Correctness | Checks factual accuracy against expected answers. |
| Completeness | Measures coverage of expected key information. |
| Faithfulness | Checks whether answers are grounded in retrieved context. |
| Contextual Relevancy | Evaluates relevance of retrieved context. |
| Retriever Evaluation | Measures retrieval quality. |
| Scope | Checks whether responses stay within the intended domain. |
| Leakage | Evaluates potential information leakage. |
| Toxicity | Checks potentially harmful or toxic outputs. |
| Style | Evaluates response tone and teaching quality. |

*The metrics available in each evaluation run depend on the corresponding evaluation script and dataset.*

## Project Structure

```text
RAG_Evals/
│
├── evals/
│   ├── eval_rag_pipeline.py
│   ├── eval_application.py
│   └── harness.py
│
├── goldens/
│   ├── correctness_goldens.json
│   ├── faithfulness_dataset.json
│   ├── leakage_goldens.json
│   ├── retriever_goldens.json
│   ├── retriever_deepeval_goldens.json
│   ├── scope_goldens.json
│   ├── toxicity_goldens.json
│   └── generate_goldens.py
│
├── resources/
│   └── deepeval_intro.py
│
├── src/
│   ├── app.py
│   ├── generator.py
│   ├── rag_pipeline.py
│   ├── reranker.py
│   └── retriever.py
│
├── pyproject.toml
├── uv.lock
└── README.md
```

## Tech Stack

- Python
- DeepEval
- LiteLLM
- RAG (Retrieval-Augmented Generation)
- Embedding Models
- Vector Search
- Reranking
- LLM-as-a-Judge
- Golden Dataset Evaluation

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/furrysachin/RAG-Evals-Project.git
cd RAG-Evals-Project
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

If using pip:

```powershell
pip install -e .
```

If using uv:

```powershell
uv sync
```

## Environment Configuration

Copy `.env.example` to `.env` in the project root and add your FreeModel API key:

```env
FREEMODEL_API_KEY=your_freemodel_api_key
FREEMODEL_BASE_URL=https://freemodel.in/v1
FREEMODEL_JUDGE_MODEL=claude-haiku-5.5
FREEMODEL_GENERATOR_MODEL=gpt-6.2-astra
```

The same FreeModel endpoint is configured centrally in `evals/Judge.py`. The RAG generator and golden-data generator use `FREEMODEL_GENERATOR_MODEL`; DeepEval metrics use `FREEMODEL_JUDGE_MODEL`. You can change either model ID without editing Python source.

LangSmith tracing is optional. Set `LANGSMITH_TRACING=true` and add `LANGSMITH_API_KEY` only when you want traces in your workspace. Keep tracing disabled otherwise. Add only the credentials required by your selected pipeline and evaluation scripts.

**Security:** Never commit `.env` or expose API keys in source code, logs, screenshots, or GitHub.

## Running Evaluations

Run the evaluation modules from the project root:

### Generate draft goldens (small default to limit API usage)

```powershell
uv run python -m goldens.generate_goldens --count 3
```

Review generated questions and expected answers before using them as ground truth.

### Full Evaluation Suite

```powershell
uv run python -m evals.run_suite --label "baseline check"
```

This runs model-based evaluations and can consume API quota. Start with component-level checks when debugging.

### RAG Pipeline Evaluation

```powershell
python -m evals.eval_rag_pipeline
```

### Application-level Evaluation

```powershell
python -m evals.eval_application
```

These scripts execute the RAG pipeline against golden datasets and evaluate generated outputs using the configured evaluation metrics.

## Why This Project?

Traditional RAG implementations often focus on retrieving documents and generating answers. However, a working pipeline does not automatically mean a reliable pipeline.

This project focuses on evaluating RAG systems systematically:

- Is the correct information being retrieved?
- Is the generated answer factually correct?
- Is the answer supported by the retrieved context?
- Does the answer cover the expected information?
- Does the system avoid irrelevant or unsafe responses?

The evaluation framework is designed to help identify weaknesses in individual stages of a RAG pipeline instead of relying only on subjective answer quality.

## Future Improvements

- [ ] Precision@K, Recall@K, MRR, and nDCG retrieval metrics.
- [ ] Multi-judge evaluation and judge agreement analysis.
- [ ] RAGAS integration for independent evaluation.
- [ ] Latency and token usage monitoring.
- [ ] Evaluation dashboards and historical score tracking.
- [ ] Automated regression testing.
- [ ] Adversarial and prompt-injection test cases.
- [ ] Structured evaluation reports.
- [ ] CI/CD integration for evaluation on every code change.

## Author

**Sachin Kumar**

Computer Science Graduate | AI Engineering | Generative AI | RAG Systems

- GitHub: https://github.com/furrysachin
- LinkedIn: https://www.linkedin.com/in/sachin-kumar-3476aa24a/

---

If you find this project useful, consider giving it a ⭐ on GitHub.