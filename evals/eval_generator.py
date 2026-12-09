
"""
evals/eval_generator.py

Generator evaluation:
- Faithfulness
- Answer Relevancy

Generator: src.generator.generate()
Judge: FreeModel (shared configuration)
"""

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
        async_config=AsyncConfig(run_async=False,
        async_mode=False
    )
    )
from src.generator import generate
from evals.Judge import judge_llm
from evals.harness import (
    load_goldens,
    summarize_by_metric,
    print_summary,
)

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
THRESHOLD = 0.7


def run():
    # 1. Load golden dataset
    goldens = load_goldens(GOLDEN_PATH)

    if not goldens:
        raise ValueError("Golden dataset is empty.")

    print(f"Loaded {len(goldens)} golden test cases.")

    # 2. Generate answers
    test_cases = []

    for i, g in enumerate(goldens, start=1):
        context = g["ideal_context"]

        print(f"Generating answer {i}/{len(goldens)}...")

        answer = generate(g["query"], context)

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,
                retrieval_context=context,
            )
        )

    # 3. FreeModel Judge
    judge_model = judge_llm

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge_model,
            include_reason=True,
        async_mode=False
    ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge_model,
            include_reason=True,
        async_mode=False
    ),
    ]

    # 4. Evaluate
    print("\nStarting Generator evaluation...")

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False)
    )

    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("generator", run())
