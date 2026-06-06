import os
import csv
import time
from pathlib import Path
from dotenv import load_dotenv
from langsmith import Client
from evaluator import GroqEvaluator
from rag_system import load_rag_system, traced_rag_call
from metrics import run_deepeval_metrics

load_dotenv()

PROJECT_NAME = os.getenv("LANGCHAIN_PROJECT", "rag-api-evaluation")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_pdf_db")
OUTPUT_FILE = Path("quality_dashboard.csv")

TEST_DATASET = [
    {
        "question": "What is RAG and what problem does it solve?",
        "expected": "RAG stands for Retrieval-Augmented Generation. It bridges the gap between static LLMs and dynamic private data by fetching relevant document snippets before generation, reducing hallucinations and providing grounded citations."
    },
    {
        "question": "What is the difference between keyword search and semantic search?",
        "expected": "Keyword search relies on exact term matching and frequency metrics like BM25 but fails with synonyms. Semantic search understands the underlying intent and context of a query by comparing vector distances."
    },
    {
        "question": "What is fine-tuning and when would you use it?",
        "expected": "Fine-tuning involves updating the weights of a pre-trained model on a specific task-oriented dataset to adopt a specific tone or master a specialized domain."
    },
    {
        "question": "What is the Lost in the Middle phenomenon?",
        "expected": "The Lost in the Middle phenomenon is where LLMs struggle to process information buried in the center of long contexts. RAG systems must rank retrieved chunks to place critical data at the beginning or end."
    },
    {
        "question": "What is hallucination in LLMs?",
        "expected": "Hallucinations occur when an LLM generates factually incorrect or nonsensical information with high confidence, particularly in creative tasks."
    }
]


def get_trace_latency(question: str, project_name: str) -> float | None:
    client = Client()
    runs = list(client.list_runs(
        project_name=project_name,
        run_type="chain",
        limit=50
    ))
    for run in runs:
        if run.name == "rag_query" and run.inputs:
            if run.inputs.get("question", "") == question:
                if run.end_time and run.start_time:
                    return round((run.end_time - run.start_time).total_seconds(), 3)
    return None


def build_quality_dashboard(test_dataset, chain, evaluator) -> list:
    report = []
    for item in test_dataset:
        question = item["question"]
        expected = item["expected"]
        print(f"\nProcessing: {question[:50]}...")

        rag_result = traced_rag_call(question, chain)
        print(f"  Answer: {rag_result['answer'][:60]}...")

        time.sleep(3)
        latency = get_trace_latency(question, PROJECT_NAME)
        print(f"  Latency: {latency}s")

        print(f"  Running metrics...")
        scores = run_deepeval_metrics(rag_result, expected, evaluator)
        time.sleep(30)

        row = {
            "question": question,
            "answer": rag_result["answer"][:200],
            "has_answer": rag_result["has_answer"],
            "latency_seconds": latency,
            "faithfulness": scores["FaithfulnessMetric"]["score"],
            "faithfulness_pass": scores["FaithfulnessMetric"]["passed"],
            "answer_relevancy": scores["AnswerRelevancyMetric"]["score"],
            "answer_relevancy_pass": scores["AnswerRelevancyMetric"]["passed"],
            "hallucination": scores["HallucinationMetric"]["score"],
            "hallucination_pass": scores["HallucinationMetric"]["passed"],
            "passed_all": all(v["passed"] for v in scores.values())
        }
        report.append(row)
        print(f"  Passed all: {row['passed_all']}")
    return report


def export_dashboard(report: list, output_file: Path) -> None:
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    print(f"\nDashboard exported to {output_file.name}")


def print_dashboard_summary(report: list) -> None:
    print("\n" + "="*70)
    print("QUALITY DASHBOARD SUMMARY")
    print("="*70)
    print(f"{'Question':<40} {'Latency':>8} {'Faith':>6} {'Relev':>6} {'Hall':>6} {'Pass':>5}")
    print("-"*70)

    for row in report:
        print(
            f"{row['question'][:38]:<40} "
            f"{str(row['latency_seconds']):>8} "
            f"{row['faithfulness']:>6.2f} "
            f"{row['answer_relevancy']:>6.2f} "
            f"{row['hallucination']:>6.2f} "
            f"{'✅' if row['passed_all'] else '❌':>5}"
        )

    avg_faith = sum(r["faithfulness"] for r in report) / len(report)
    avg_relev = sum(r["answer_relevancy"] for r in report) / len(report)
    avg_hall = sum(r["hallucination"] for r in report) / len(report)
    avg_latency = sum(r["latency_seconds"] or 0 for r in report) / len(report)

    print("-"*70)
    print(f"{'AVERAGES':<40} {avg_latency:>8.3f} {avg_faith:>6.2f} {avg_relev:>6.2f} {avg_hall:>6.2f}")
    print("="*70)


if __name__ == "__main__":
    print("Loading RAG system...")
    chain, retriever = load_rag_system(CHROMA_DIR)
    evaluator = GroqEvaluator()

    print("Building Quality Dashboard...")
    print("Note: Takes 5-10 minutes due to rate limiting.")

    report = build_quality_dashboard(TEST_DATASET, chain, evaluator)
    export_dashboard(report, OUTPUT_FILE)
    print_dashboard_summary(report)