
"""
evals/eval_rag_pipeline.py

Evaluate complete RAG pipeline using:
- Contextual Relevancy
- Faithfulness
- Answer Relevancy

Generator: FreeModel
Judge: FreeModel (shared configuration)
"""

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
        async_config=AsyncConfig(run_async=False,
        async_mode=False
    )
    )
from deepeval.evaluate.configs import AsyncConfig
from evals.Judge import judge_llm
from src.rag_pipeline import RagPipeline
from evals.harness import (
    load_goldens,
    summarize_by_metric,
    print_summary,
        async_config=AsyncConfig(run_async=False)
    )

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
THRESHOLD = 0.7
JUDGE_MODEL = judge_llm

def run(rag):

    # 1. Load golden dataset
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []

    # 2. Run RAG pipeline
    for index, golden in enumerate(goldens, start=1):

        print(
            f"\nRunning RAG query {index}/{len(goldens)}..."
        )

        result = rag.invoke(golden["query"])

        context = result["context"]

        # DeepEval expects retrieval_context as list[str]
        if isinstance(context, str):
            context = [context]

        test_case = LLMTestCase(
            input=golden["query"],
            actual_output=result["answer"],
            retrieval_context=context,
        )

        test_cases.append(test_case)

    # 3. Define RAG Triad metrics
    metrics = [
        ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
        async_mode=False
    ),
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
        async_mode=False
    ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=JUDGE_MODEL,
            include_reason=True,
        async_mode=False
    ),
    ]
    # 4. Evaluate
    print("\nStarting DeepEval evaluation...")

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(
            run_async=False,
            throttle_value=1,
            max_concurrent=2,
        ),
        error_config=None,
    )
    return summarize_by_metric(result)


def run_local():

    rag = RagPipeline()

    return run(rag)


if __name__ == "__main__":

    summary = run_local()

    print_summary(
        "rag_pipeline",
        summary,
    )
