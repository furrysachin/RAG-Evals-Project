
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
)
from src.generator import generate
from evals.Judge import judge_llm
from evals.harness import (
    load_goldens,
    summarize_by_metric,
    print_summary,
)

    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("generator", run())
