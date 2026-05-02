"""
rag.py — Retrieval-Augmented Generation pipeline.

Takes retrieved context chunks + the user question and sends them to an LLM
to produce a grounded, cited answer.

Supports:
  - OpenAI  (GPT-4o-mini)
  - Google  (Gemini 2.5 Flash)
  - Fallback echo (no API key — returns context directly)
"""

import os
import httpx
from typing import List


def _get_keys():
    """Read keys lazily so load_dotenv() in main.py has already run."""
    return os.getenv("OPENAI_API_KEY", ""), os.getenv("GEMINI_API_KEY", "")


# ── With document context (RAG) ────────────────────────────────────────────────

async def generate_answer(question: str, context_chunks: List[str]) -> str:
    """
    Build a RAG prompt from the retrieved chunks and ask the LLM
    to answer using that context, falling back to general knowledge if needed.
    """
    openai_key, gemini_key = _get_keys()
    context = "\n\n---\n\n".join(context_chunks)

    system_prompt = (
        "You are Vectora, a helpful AI assistant. "
        "Answer the user's question using the context provided below when relevant. "
        "If the context isn't enough, answer from your general knowledge naturally and concisely."
    )

    user_message = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    if openai_key:
        return await _openai_chat(openai_key, system_prompt, user_message)
    elif gemini_key:
        return await _gemini_chat(gemini_key, system_prompt, user_message)
    else:
        return _fallback_answer(question, context_chunks)


# ── Without document context (general knowledge) ──────────────────────────────

async def direct_answer(question: str) -> str:
    """
    Answer a question purely from the LLM's general knowledge
    when no documents are stored yet.
    """
    openai_key, gemini_key = _get_keys()

    system_prompt = (
        "You are Vectora, a helpful and knowledgeable AI assistant. "
        "Answer the user's question clearly and concisely."
    )

    user_message = f"Question: {question}\n\nAnswer:"

    if openai_key:
        return await _openai_chat(openai_key, system_prompt, user_message)
    elif gemini_key:
        return await _gemini_chat(gemini_key, system_prompt, user_message)
    else:
        return (
            "No LLM API key is configured. "
            "Please set GEMINI_API_KEY or OPENAI_API_KEY in the backend .env file."
        )


# ── OpenAI chat completion ─────────────────────────────────────────────────────

async def _openai_chat(openai_key: str, system_prompt: str, user_message: str) -> str:
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {openai_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_message},
                ],
                "temperature": 0.3,
                "max_tokens": 800,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


# ── Gemini chat completion ─────────────────────────────────────────────────────

async def _gemini_chat(gemini_key: str, system_prompt: str, user_message: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={gemini_key}"
    )
    combined = f"{system_prompt}\n\n{user_message}"
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            url,
            json={
                "contents": [{"parts": [{"text": combined}]}],
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": 800},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()


# ── Fallback (no API key) ──────────────────────────────────────────────────────

def _fallback_answer(question: str, context_chunks: List[str]) -> str:
    """
    When no API key is set, echo back the retrieved context so the user
    can still verify the retrieval pipeline is working.
    """
    preview = context_chunks[0][:300] if context_chunks else "No context available."
    return (
        f"No LLM API key configured.\n\n"
        f"Your question: \"{question}\"\n\n"
        f"Top retrieved context:\n{preview}...\n\n"
        f"To enable AI answers, set OPENAI_API_KEY or GEMINI_API_KEY."
    )
