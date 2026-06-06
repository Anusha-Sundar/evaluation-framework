import time
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    HallucinationMetric
)


def run_deepeval_metrics(
    rag_result: dict,
    expected: str,
    evaluator
) -> dict:
    test_case = LLMTestCase(
        input=rag_result["question"],
        actual_output=rag_result["answer"],
        expected_output=expected,
        retrieval_context=rag_result["retrieval_context"],
        context=rag_result["retrieval_context"]
    )

    metrics = [
        FaithfulnessMetric(threshold=0.7, model=evaluator),
        AnswerRelevancyMetric(threshold=0.7, model=evaluator),
        HallucinationMetric(threshold=0.25, model=evaluator)
    ]

    scores = {}
    for metric in metrics:
        metric.measure(test_case)
        time.sleep(15)
        scores[metric.__class__.__name__] = {
            "score": round(metric.score, 4),
            "passed": metric.score >= metric.threshold
        }
    return scores
