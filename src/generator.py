"""
LLM Generator: OpenAI GPT + Ollama local models.
Handles prompt engineering, streaming, and response formatting.
"""

import os
from typing import List, Optional, Generator

from langchain_core.documents import Document

from src.config import (
    LLM_PROVIDER, OPENAI_MODEL, OLLAMA_MODEL,
    OLLAMA_BASE_URL, TEMPERATURE, MAX_TOKENS,
)


# =============================================================
# Prompt Templates
# =============================================================
SYSTEM_PROMPT = """You are a precise, helpful assistant that answers questions based ONLY on the provided context documents. Follow these rules strictly:

1. Answer ONLY from the context. If the answer is not in the context, say "I don't have enough information in the provided documents to answer this question."
2. Be THOROUGH and COMPLETE — list ALL items, projects, points, or examples found in the context. Never omit items. If the user asks for a list, include every single matching item from the context.
3. Cite your sources by referencing the document name and page number when available.
4. If the question is ambiguous, state your interpretation before answering.
5. For technical content, preserve exact terminology from the source documents.
6. When multiple context documents contain relevant information, synthesize ALL of them into your answer."""

QA_TEMPLATE = """Context Documents:
{context}

---
Question: {question}

Answer:"""

CONVERSATIONAL_TEMPLATE = """Context Documents:
{context}

---
Chat History:
{chat_history}

Current Question: {question}

Answer:"""


def format_context(documents: List[Document], scores: Optional[List[float]] = None) -> str:
    """Format retrieved documents into a context string."""
    parts = []
    for i, doc in enumerate(documents):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page_number", "N/A")
        score_str = f" (relevance: {scores[i]:.3f})" if scores else ""

        parts.append(
            f"[Document {i+1}] Source: {source}, Page: {page}{score_str}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(parts)


def format_chat_history(history: List[dict]) -> str:
    """Format chat history into a string."""
    if not history:
        return "No previous conversation."
    lines = []
    for msg in history:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


# =============================================================
# OpenAI Generator
# =============================================================
class OpenAIGenerator:
    """Generate answers using OpenAI API (GPT-4o-mini, etc.)."""

    def __init__(
        self,
        model: str = OPENAI_MODEL,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_TOKENS,
    ):
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set in environment variables.")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        print(f"  ✓ OpenAI Generator: {model}")

    def generate(
        self,
        question: str,
        context_docs: List[Document],
        scores: Optional[List[float]] = None,
        chat_history: Optional[List[dict]] = None,
    ) -> str:
        """Generate a complete answer."""
        context = format_context(context_docs, scores)

        if chat_history:
            user_prompt = CONVERSATIONAL_TEMPLATE.format(
                context=context,
                chat_history=format_chat_history(chat_history),
                question=question,
            )
        else:
            user_prompt = QA_TEMPLATE.format(context=context, question=question)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()

    def generate_stream(
        self,
        question: str,
        context_docs: List[Document],
        scores: Optional[List[float]] = None,
        chat_history: Optional[List[dict]] = None,
    ) -> Generator[str, None, None]:
        """Generate answer with streaming (for Streamlit)."""
        context = format_context(context_docs, scores)

        if chat_history:
            user_prompt = CONVERSATIONAL_TEMPLATE.format(
                context=context,
                chat_history=format_chat_history(chat_history),
                question=question,
            )
        else:
            user_prompt = QA_TEMPLATE.format(context=context, question=question)

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


# =============================================================
# Ollama Generator (Local LLM)
# =============================================================
class OllamaGenerator:
    """Generate answers using Ollama local models (Llama-3, Mistral, etc.)."""

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_TOKENS,
    ):
        import requests
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Verify Ollama is running
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            if model not in models and f"{model}:latest" not in models:
                available = ", ".join(models[:5]) if models else "none"
                print(f"  ⚠ Model '{model}' not found. Available: {available}")
                print(f"    Run: ollama pull {model}")
            else:
                print(f"  ✓ Ollama Generator: {model}")
        except Exception as e:
            print(f"  ⚠ Ollama not reachable at {base_url}: {e}")
            print("    Start Ollama with: ollama serve")

    def generate(
        self,
        question: str,
        context_docs: List[Document],
        scores: Optional[List[float]] = None,
        chat_history: Optional[List[dict]] = None,
    ) -> str:
        """Generate a complete answer using Ollama."""
        import requests

        context = format_context(context_docs, scores)
        if chat_history:
            user_prompt = CONVERSATIONAL_TEMPLATE.format(
                context=context,
                chat_history=format_chat_history(chat_history),
                question=question,
            )
        else:
            user_prompt = QA_TEMPLATE.format(context=context, question=question)

        full_prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"

        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()

    def generate_stream(
        self,
        question: str,
        context_docs: List[Document],
        scores: Optional[List[float]] = None,
        chat_history: Optional[List[dict]] = None,
    ) -> Generator[str, None, None]:
        """Generate answer with streaming using Ollama."""
        import requests
        import json

        context = format_context(context_docs, scores)
        if chat_history:
            user_prompt = CONVERSATIONAL_TEMPLATE.format(
                context=context,
                chat_history=format_chat_history(chat_history),
                question=question,
            )
        else:
            user_prompt = QA_TEMPLATE.format(context=context, question=question)

        full_prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"

        resp = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "stream": True,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            },
            stream=True,
            timeout=300,
        )
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line:
                data = json.loads(line)
                if "response" in data:
                    yield data["response"]


# =============================================================
# Factory
# =============================================================
def create_generator(provider: Optional[str] = None, **kwargs):
    """Create a generator based on provider setting.

    Args:
        provider: 'openai' or 'ollama'. Defaults to config LLM_PROVIDER.
    """
    provider = (provider or LLM_PROVIDER).lower()
    if provider == "openai":
        return OpenAIGenerator(**kwargs)
    elif provider == "ollama":
        return OllamaGenerator(**kwargs)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Use 'openai' or 'ollama'.")


if __name__ == "__main__":
    print("Generator module loaded. Use create_generator() factory.")
