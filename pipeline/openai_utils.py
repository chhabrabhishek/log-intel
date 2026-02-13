"""
Shared LLM client using Ollama (local).
"""

from openai import OpenAI
from config import OLLAMA_BASE_URL, OLLAMA_MODEL


def get_client() -> OpenAI:
    """Return an Ollama client via OpenAI-compatible API."""
    return OpenAI(base_url=f"{OLLAMA_BASE_URL}/v1", api_key="ollama")


def chat_completion(client: OpenAI, messages: list[dict], temperature: float = 0.3,
                    max_tokens: int = 1500) -> str:
    """Call Ollama chat completions."""
    response = client.chat.completions.create(
        model=OLLAMA_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content
