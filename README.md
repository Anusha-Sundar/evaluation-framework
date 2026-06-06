# Evaluation Framework

A production-grade LLM evaluation pipeline for RAG systems built with DeepEval and LangSmith. Measures Faithfulness, Answer Relevancy, and Hallucination across a test dataset and exports results to CSV.

This framework evaluates the [RAG API](https://github.com/Anusha-Sundar/rag-api) — a live deployed RAG system on Azure Container Apps.

## What It Does

```
Test questions (5)
      ↓
Real RAG chain — ChromaDB + Groq LLM
      ↓
LangSmith traces — latency per question
      ↓
DeepEval metrics — Faithfulness, Answer Relevancy, Hallucination
      ↓
Quality Dashboard CSV + Summary Table
```

## Evaluation Results

Evaluated against 5 test questions from the AI Technical Corpus.

| Question | Latency | Faithfulness | Answer Relevancy | Hallucination | Pass |
|---|---|---|---|---|---|
| What is RAG and what problem does it solve? | 0.93s | 0.67 | 1.00 | 0.33 | ❌ |
| What is the difference between keyword and semantic search? | 0.27s | 1.00 | 1.00 | 1.00 | ✅ |
| What is fine-tuning and when would you use it? | 1.05s | 0.50 | 0.80 | 0.33 | ❌ |
| What is the Lost in the Middle phenomenon? | 0.26s | 1.00 | 0.83 | 0.00 | ❌ |
| What is hallucination in LLMs? | 0.76s | 0.50 | 1.00 | 0.77 | ✅ |
| **AVERAGE** | **0.65s** | **0.73** | **0.93** | **0.49** | |

**Key findings:**
- **Answer Relevancy 0.93** — system consistently addresses what was asked
- **Faithfulness 0.73** — primary improvement target. Some answers go beyond retrieved context suggesting the LLM draws on training knowledge rather than purely retrieved chunks
- **Average latency 0.65s** — sub-second response time in production
- **Improvement plan:** Tighten system prompt guardrails, improve chunk overlap, add post-generation faithfulness check

## Metrics Explained

| Metric | Measures | Inputs Needed |
|---|---|---|
| Faithfulness | Is the answer faithful to retrieved context? Did the model hallucinate or contradict sources? | answer + retrieval_context |
| Answer Relevancy | Does the answer address what was actually asked? | question + answer |
| Hallucination | Did the model generate facts not present in any retrieved chunk? | answer + context |

**LLM-as-a-judge:** DeepEval uses an LLM to score outputs semantically — not rule-based string matching. This handles paraphrasing and semantic equivalence correctly.

## Tech Stack

| Component | Technology |
|---|---|
| Evaluation Framework | DeepEval |
| Observability | LangSmith — traces every LLM call |
| Judge Model | Groq LLaMA 3.1 8b |
| RAG System | LangChain LCEL + ChromaDB + Groq |
| Export | CSV — combined latency + metric scores |

## Project Structure

```
evaluation-framework/
├── evaluator.py           # GroqEvaluator — custom DeepEval judge using Groq
├── rag_system.py          # load_rag_system, traced_rag_call with LangSmith
├── metrics.py             # run_deepeval_metrics — Faithfulness, Relevancy, Hallucination
├── dashboard.py           # Orchestrator — build, export, print quality dashboard
├── quality_dashboard.csv  # Actual evaluation results
└── requirements.txt       # Dependencies
```

## Setup

```bash
git clone https://github.com/Anusha-Sundar/evaluation-framework.git
cd evaluation-framework
pip install -r requirements.txt
```

Create `.env`:

```bash
GROQ_API_KEY=your_groq_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=rag-api-evaluation
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
CHROMA_DIR=path/to/your/chroma_db
```

## Run

```bash
python dashboard.py
```

Output:

```
======================================================================
QUALITY DASHBOARD SUMMARY
======================================================================
Question                                  Latency  Faith  Relev   Hall  Pass
----------------------------------------------------------------------
What is RAG and what problem does it s      0.932   0.67   1.00   0.33    ❌
What is the difference between keyword      0.267   1.00   1.00   1.00    ✅
What is fine-tuning and when would you      1.045   0.50   0.80   0.33    ❌
What is the Lost in the Middle phenome      0.257   1.00   0.83   0.00    ❌
What is hallucination in LLMs?              0.760   0.50   1.00   0.77    ✅
----------------------------------------------------------------------
AVERAGES                                    0.652   0.73   0.93   0.49
======================================================================
```

Results exported to `quality_dashboard.csv`.

## Note on Judge Model

This pipeline uses `llama-3.1-8b-instant` as the evaluation judge via Groq's free tier. Smaller judge models can produce inconsistent scores on complex metrics like ContextualPrecision. For production evaluation a larger judge model (GPT-4 or llama-3.3-70b) is recommended for more reliable scoring.

## Related

- [RAG API](https://github.com/Anusha-Sundar/rag-api) — the system being evaluated
- [LangSmith Project](https://smith.langchain.com) — live traces