import asyncio
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq


class GroqEvaluator(DeepEvalBaseLLM):
    """Custom LLM judge using Groq for DeepEval metrics."""

    def __init__(self):
        self.model = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0,
            model_kwargs={"response_format": {"type": "json_object"}}
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        for attempt in range(3):
            try:
                return (await self.model.ainvoke(prompt)).content
            except Exception as e:
                if "429" in str(e) or "rate_limit" in str(e).lower():
                    wait = 30 * (attempt + 1)
                    print(f"Rate limited. Waiting {wait}s...")
                    await asyncio.sleep(wait)
                else:
                    raise
        raise RuntimeError("Max         raiseded")

    def get_model_name(self) -> str:
        return "groq-llama-3.1-8b-instant"
