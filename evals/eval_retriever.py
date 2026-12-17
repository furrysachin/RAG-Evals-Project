"""Evaluate retrieval quality before and after cross-encoder reranking.

LLM-judge metrics assess semantic contextual recall/precision on the reranked
context. Deterministic session-level ranking metrics compare the bi-encoder
shortlist with the reranked top-k, using source-session labels in the goldens.
Session metrics are a coarse proxy (not chunk-level relevance ground truth).
"""
from __future__ import annotations

import math
import re
import time

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric

from evals.Judge import judge_llm
from evals.harness import load_goldens, summarize_by_metric

GOLDEN_PATH = "goldens/retriever_goldens.json"
THRESHOLD = 0.7


def _session_id(value):
    match = re.search(r"(\d+)", str(value or ""))
    return match.group(1) if match else None


def _relevant_sessions(golden):
    explicit = golden.get("relevant_sessions")
    if explicit:
        return {str(value) for value in explicit}
    fallback = _session_id(golden.get("source"))
    return {fallback} if fallback else set()


def _percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    low, high = math.floor(index), math.ceil(index)
    if low == high:
        return float(ordered[low])
    return float(ordered[low] * (high - index) + ordered[high] * (index - low))


def _rank_metrics(rows, k):
    """Compute session-label P/R@k, MRR@k and binary nDCG@k."""
    precisions, recalls, reciprocal_ranks, ndcgs = [], [], [], []
    for docs, relevant in rows:
        ranked = [str(_session_id(doc.metadata.get("session"))) for doc in docs[:k]]
        hits = [session in relevant for session in ranked]
        unique_hits = len({session for session, hit in zip(ranked, hits) if hit})
        precisions.append(sum(hits) / max(len(ranked), 1))
        recalls.append(unique_hits / max(len(relevant), 1))
        first = next((i + 1 for i, hit in enumerate(hits) if hit), None)
        reciprocal_ranks.append(1.0 / first if first else 0.0)
        dcg = sum((1.0 / math.log2(i + 2)) for i, hit in enumerate(hits) if hit)
        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
        ndcgs.append(dcg / idcg if idcg else 0.0)
    return {
        "precision_at_k": sum(precisions) / len(precisions),
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr_at_k": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "ndcg_at_k": sum(ndcgs) / len(ndcgs),
        "n": len(rows),
    }


def _metric_summary(values):
    return {"avg_score": sum(values) / len(values) if values else 0.0,
            "min_score": min(values) if values else 0.0,
            "max_score": max(values) if values else 0.0,
            "pass_rate": 100.0 * sum(v >= THRESHOLD for v in values) / len(values) if values else 0.0,
            "n": len(values)}


def run(retriever=None):
    """Evaluate supplied RerankingRetriever; returns DeepEval + rank/latency metrics."""
    if retriever is None:
        from src.reranker import RerankingRetriever
        retriever = RerankingRetriever()

    goldens = load_goldens(GOLDEN_PATH)
    if not goldens:
        raise ValueError(f"No golden test cases found in {GOLDEN_PATH}")

    top_k = int(getattr(retriever, "top_k", 5))
    fetch_k = int(getattr(retriever, "fetch_k", max(top_k * 2, 10)))
    base_rows, reranked_rows = [], []
    base_ms, reranked_ms = [], []
    test_cases = []

    for index, golden in enumerate(goldens, start=1):
        query = golden["query"]
        relevant = _relevant_sessions(golden)
        if not relevant:
            raise ValueError(f"{golden.get('id', index)} has no relevant source-session label.")

        start = time.perf_counter()
        candidates = retriever.store.similarity_search(query, k=fetch_k)
        base_ms.append((time.perf_counter() - start) * 1000)
        base_docs = candidates[:top_k]
        base_rows.append((base_docs, relevant))

        start = time.perf_counter()
        reranked_docs = retriever.invoke(query)
        reranked_ms.append((time.perf_counter() - start) * 1000)
        reranked_rows.append((reranked_docs, relevant))

        context = [doc.page_content for doc in reranked_docs]
        test_cases.append(LLMTestCase(
            input=query,
            actual_output="Retriever-only evaluation; answer generation is not measured.",
            expected_output=golden["ideal_answer"],
            retrieval_context=context,
        ))
        print(f"Retrieved {len(base_docs)} base / {len(reranked_docs)} reranked chunks "
              f"for {golden.get('id', index)} ({index}/{len(goldens)})")

    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=judge_llm,
                               include_reason=True, async_mode=False),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=judge_llm,
                                  include_reason=True, async_mode=False),
    ]
    result = evaluate(test_cases=test_cases, metrics=metrics,
                      async_config=AsyncConfig(run_async=False))
    summary = summarize_by_metric(result)

    base = _rank_metrics(base_rows, top_k)
    reranked = _rank_metrics(reranked_rows, top_k)
    for label, values in (("base", base), ("reranked", reranked)):
        for metric_name in ("precision_at_k", "recall_at_k", "mrr_at_k", "ndcg_at_k"):
            summary[f"{label}_{metric_name}"] = _metric_summary(
                [values[metric_name]]
            )
    summary["base_latency_p95_ms"] = {"p95_ms": _percentile(base_ms, 0.95), "n": len(base_ms)}
    summary["reranked_latency_p95_ms"] = {"p95_ms": _percentile(reranked_ms, 0.95), "n": len(reranked_ms)}
    summary["reranking_delta"] = {
        "precision_at_k": reranked["precision_at_k"] - base["precision_at_k"],
        "recall_at_k": reranked["recall_at_k"] - base["recall_at_k"],
        "mrr_at_k": reranked["mrr_at_k"] - base["mrr_at_k"],
        "ndcg_at_k": reranked["ndcg_at_k"] - base["ndcg_at_k"],
    }
    return summary


if __name__ == "__main__":
    from evals.harness import print_summary
    print_summary("retriever", run())
