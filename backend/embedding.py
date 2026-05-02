"""
embedding.py — Embedding provider abstraction.

Supports:
  • OpenAI  (text-embedding-3-small, 1536-dim)
  • Gemini  (embedding-001, 768-dim)
  • Dummy   (random unit vectors, for testing without an API key)

The active provider is detected from environment variables.
A warning is logged whenever the embedding dimension changes between
calls, so dimension-mismatch bugs are caught early.
"""

import hashlib
import logging
import math
import os
import random
from typing import List, Optional

logger = logging.getLogger(__name__)

# ── Dimension tracking (mismatch detection) ────────────────────────────────────
_LAST_DIM: Optional[int] = None


def _check_dim(vec: List[float]) -> List[float]:
    global _LAST_DIM
    dim = len(vec)
    if _LAST_DIM is not None and dim != _LAST_DIM:
        logger.warning(
            "Embedding dimension changed from %d to %d! "
            "Cosine scores will be unreliable — clear the store or keep one provider.",
            _LAST_DIM, dim,
        )
    _LAST_DIM = dim
    return vec


# ── Normalisation helper ───────────────────────────────────────────────────────

def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


# ── OpenAI ─────────────────────────────────────────────────────────────────────

def _embed_openai(text: str) -> List[float]:
    try:
        import openai
    except ImportError:
        raise RuntimeError("openai package not installed. Run: pip install openai")

    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text.replace("\n", " "),
    )
    return _check_dim(response.data[0].embedding)


# ── Google Gemini ──────────────────────────────────────────────────────────────

def _embed_gemini(text: str) -> List[float]:
    try:
        import google.generativeai as genai
    except ImportError:
        raise RuntimeError(
            "google-generativeai package not installed. "
            "Run: pip install google-generativeai"
        )

    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    result = genai.embed_content(
        model="models/gemini-embedding-2",
        content=text,
        task_type="retrieval_document",
    )
    return _check_dim(result["embedding"])


# ── Dummy (deterministic random, no API needed) ────────────────────────────────

def _embed_dummy(text: str) -> List[float]:
    """
    Deterministic 384-dim unit vector derived from the text's SHA-256 hash.
    The same text always returns the same vector, so searches are consistent.
    """
    seed = int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2 ** 32)
    rng  = random.Random(seed)
    vec  = [rng.gauss(0, 1) for _ in range(384)]
    return _check_dim(_l2_normalize(vec))


# ── Public API ─────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> List[float]:
    """
    Return a unit-normalised embedding for *text*.

    Provider selection (first match wins):
      1. OPENAI_API_KEY  in environment → OpenAI
      2. GEMINI_API_KEY  in environment → Gemini
      3. Fallback                       → Dummy
    """
    if os.getenv("OPENAI_API_KEY"):
        logger.debug("Using OpenAI embedding provider")
        return _embed_openai(text)

    if os.getenv("GEMINI_API_KEY"):
        logger.debug("Using Gemini embedding provider")
        return _embed_gemini(text)

    logger.debug("No API key found — using dummy embedding provider")
    return _embed_dummy(text)


def get_embedding_dim() -> Optional[int]:
    """Return the last observed embedding dimension (None if no call yet)."""
    return _LAST_DIM
