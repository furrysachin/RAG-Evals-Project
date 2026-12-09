
import json
import os
import re
import asyncio

from dotenv import load_dotenv
from openai import OpenAI

from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)

from src.reranker import RerankingRetriever


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"
THRESHOLD = 0.7

FREEAPI_KEY = os.getenv("FREEAPI_KEY")

if not FREEAPI_KEY:
    raise ValueError(
        "FREEAPI_KEY missing. Add it to your .env file."
    )


# ==========================================
# 2. GROQ CUSTOM DEEPEVAL JUDGE
# ==========================================

class GroqJudge(DeepEvalBaseLLM):

    def __init__(self, model: str, api_key: str):
        self.model = model

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=120.0,
            max_retries=2,
        )

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model

    def generate(self, prompt: str, schema=None):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise RAG evaluation judge. "
                        "Follow the output format requested in the user prompt. "
                        "Return valid JSON only when JSON is requested. "
                        "Do not use markdown code fences."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0,
            max_completion_tokens=4096,
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Groq returned an empty response.")

        content = content.strip()

        # --------------------------------------
        # Parse JSON when DeepEval provides schema
        # --------------------------------------

        if schema:

            # Remove markdown fences if model adds them
            content = re.sub(
                r"^```(?:json)?\s*|\s*```$",
                "",
                content,
                flags=re.IGNORECASE,
            ).strip()

            try:
                data = json.loads(content)

            except json.JSONDecodeError:

                # Try extracting the first JSON object
                start = content.find("{")

                if start == -1:
                    raise ValueError(
                        f"No JSON object found in Groq response: {content[:500]}"
                    )

                try:
                    data, _ = json.JSONDecoder().raw_decode(
                        content[start:]
                    )

                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Groq returned invalid JSON. "
                        f"Response: {content[:1000]}"
                    ) from exc

            # Pydantic v2
            if hasattr(schema, "model_validate"):
                return schema.model_validate(data)

            # Pydantic v1
            if hasattr(schema, "parse_obj"):
                return schema.parse_obj(data)

            # Generic fallback
            return schema(**data)

        return content

    async def a_generate(self, prompt: str, schema=None):
        return await asyncio.to_thread(
            self.generate,
            prompt,
            schema,
        )


# ==========================================
# 3. INITIALIZE JUDGE
# ==========================================

JUDGE_MODEL = GroqJudge(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
)

print(f"Judge model: {JUDGE_MODEL.get_model_name()}")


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
print("STARTING GROQ-BASED RAG RETRIEVAL EVALUATION")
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
