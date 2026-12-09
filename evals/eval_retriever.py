"""Retriever-only evaluation using the shared FreeModel judge."""
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric

from evals.Judge import judge_llm
from evals.harness import load_goldens, summarize_by_metric

GOLDEN_PATH = "goldens/retriever_goldens.json"
THRESHOLD = 0.7


def run(retriever=None,
        async_config=AsyncConfig(run_async=False),
        async_mode=False
    ):
    """Evaluate the supplied pipeline retriever, or create one for standalone use."""
    if retriever is None:
        from src.reranker import RerankingRetriever
        retriever = RerankingRetriever()

    goldens = load_goldens(GOLDEN_PATH)
    if not goldens:
        raise ValueError(f"No golden test cases found in {GOLDEN_PATH}")

    test_cases = []
    for index, golden in enumerate(goldens, start=1):
        query = golden["query"]
        docs = retriever.invoke(query)
        context = [doc.page_content for doc in docs]
        test_cases.append(
            LLMTestCase(
                input=query,
                actual_output="Retriever-only evaluation; answer generation is not measured.",
                expected_output=golden["ideal_answer"],
                retrieval_context=context,
            )
        )
        print(f"Retrieved {len(context)} chunks for case {index}/{len(goldens)}")

    metrics = [
        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=judge_llm,
            include_reason=True,
            async_mode=False,
        ),
        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=judge_llm,
            include_reason=True,
            async_mode=False,
        ),
    ]
    result = evaluate(test_cases=test_cases, metrics=metrics,
        async_config=AsyncConfig(run_async=False)
    )
    return summarize_by_metric(result)


if __name__ == "__main__":
    from evals.harness import print_summary
    print_summary("retriever", run())
