
"""
evals/eval_generator.py

Generator evaluation:
- Faithfulness
- Answer Relevancy

Generator: src.generator.generate()
Judge: FreeAIAPI (GPT-4o-mini)
"""

import os
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.models import OpenAIModel
from src.generator import generate
from evals.harness import (
    load_goldens,
    summarize_by_metric,
    print_summary,
)

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
THRESHOLD = 0.7


def get_judge():
    api_key = os.getenv("FREEAIAPI_KEY")
    base_url = os.getenv(
        "FREEAIAPI_BASE_URL",
        "https://api.freeaiapi.ai/v1"
    )

    if not api_key:
        raise ValueError(
            "FREEAIAPI_KEY missing. Check your .env file."
        )

    return OpenAIModel(
        model="gpt-4o-mini",
        api_key=api_key,
        base_url=base_url,
        temperature=0,
    )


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

    # 3. FreeAIAPI Judge
    judge_model = get_judge()

    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge_model,
            include_reason=True,
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge_model,
            include_reason=True,
        ),
    ]

    # 4. Evaluate
    print("\nStarting Generator evaluation...")

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
    )

    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("generator", run())
