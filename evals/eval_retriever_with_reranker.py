import json
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from src.reranker import RerankingRetriever
from evals.Judge import judge_llm

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"
THRESHOLD = 0.7
JUDGE_MODEL = judge_llm


# ==========================================
# 4. LOAD GOLDEN DATASET
# ==========================================

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    goldens = json.load(f)

print(f"\nLoaded {len(goldens)} golden test cases.")


# ==========================================
# 5. RUN RETRIEVER
# ==========================================

retriever = RerankingRetriever()

test_cases = []

for index, golden in enumerate(goldens, start=1):

    retrieved = retriever.invoke(golden["query"])

    retrieval_context = [
        doc.page_content
        for doc in retrieved
    ]

    test_case = LLMTestCase(
        input=golden["query"],
        expected_output=golden["ideal_answer"],
        retrieval_context=retrieval_context,
        actual_output="Generator not evaluated in this run",
    )

    test_cases.append(test_case)

    print(
        f"Retrieved {len(retrieval_context)} chunks "
        f"for test case {index}/{len(goldens)}"
    )


# ==========================================
# 6. DEFINE RETRIEVAL METRICS
# ==========================================

recall_metric = ContextualRecallMetric(
    threshold=THRESHOLD,
    model=JUDGE_MODEL,
    include_reason=True,
    async_mode=False,
)

precision_metric = ContextualPrecisionMetric(
    threshold=THRESHOLD,
    model=JUDGE_MODEL,
    include_reason=True,
    async_mode=False,
)

metrics = [
    ("Contextual Recall", recall_metric),
    ("Contextual Precision", precision_metric),
]


# ==========================================
# 7. SEQUENTIAL EVALUATION
# ==========================================

print("\n" + "=" * 55)
print("STARTING FREEMODEL-BASED RAG RETRIEVAL EVALUATION")
print("=" * 55)

results = {
    "Contextual Recall": [],
    "Contextual Precision": [],
}

for index, test_case in enumerate(test_cases, start=1):

    print(f"\n{'=' * 45}")
    print(f"TEST CASE {index}/{len(test_cases)}")
    print(f"{'=' * 45}")

    for metric_name, metric in metrics:

        print(f"\nRunning {metric_name}...")

        try:
            # Synchronous metric execution
            metric.measure(test_case)

            score = metric.score
            reason = metric.reason

            results[metric_name].append(score)

            print(f"Score: {score:.4f}")
            print(f"Reason: {reason}")

            print(
                "Status:",
                "PASS" if metric.is_successful() else "FAIL"
            )

        except Exception as exc:

            print(f"ERROR in {metric_name}: {exc}")

            results[metric_name].append(None)


# ==========================================
# 8. FINAL RESULTS
# ==========================================

print("\n" + "=" * 55)
print("FINAL RAG RETRIEVAL EVALUATION RESULTS")
print("=" * 55)

for metric_name, scores in results.items():

    valid_scores = [
        score
        for score in scores
        if score is not None
    ]

    print(f"\n{metric_name}")

    if valid_scores:

        average_score = sum(valid_scores) / len(valid_scores)

        print(f"Average Score: {average_score:.4f}")
        print(f"Successful Cases: {len(valid_scores)}/{len(test_cases)}")
        print(f"Threshold: {THRESHOLD}")

    else:
        print("No successful evaluations.")

print("\nEvaluation run finished.")
