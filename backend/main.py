"""
Vectora — FastAPI Backend  (v2)
================================
Changes from v1:
  • SQLite-backed DocumentStore  (documents survive restarts)
  • VectorSearchEngine with FLAT / KDTree / HNSW backends
  • CORS restricted to ALLOWED_ORIGINS env var (no more wildcard in prod)
  • API key auth middleware (set API_KEY in .env to enable)
  • Web results get real cosine scores instead of hard-coded 1.0
  • Proper shutdown hook closes the SQLite connection
  • /info endpoint exposes active index backend
"""

import logging
import os

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn
from dotenv import load_dotenv

# Load environment variables from .env before importing anything that reads them
load_dotenv()

from embedding import get_embedding
from storage import DocumentStore
from search import VectorSearchEngine
from rag import generate_answer, direct_answer
from web_search import is_relevant, fetch_web_results, RELEVANCE_THRESHOLD

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

# ── Shared singletons ──────────────────────────────────────────────────────────

store  = DocumentStore()
engine = VectorSearchEngine()


# ── Lifespan (startup / shutdown) ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Vectora backend starting up — %d docs in store", store.count())
    yield
    logger.info("Vectora backend shutting down — closing DB connection")
    store.close()


# ── App setup ──────────────────────────────────────────────────────────────────

app = FastAPI(title="Vectora API", version="2.0.0", lifespan=lifespan)

# CORS — defaults to localhost dev origins; override via ALLOWED_ORIGINS env var
_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# ── Optional API-key auth middleware ──────────────────────────────────────────
# Set API_KEY=<secret> in .env to require a Bearer token on all non-root routes.
# Leave unset (or blank) to disable auth (useful for pure local dev).

API_KEY = os.getenv("API_KEY", "").strip()

@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    if API_KEY and request.url.path not in ("/", "/docs", "/openapi.json", "/redoc"):
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer ") or auth_header[7:] != API_KEY:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or missing API key"},
                headers={"WWW-Authenticate": "Bearer"},
            )
    return await call_next(request)


# ── Request / Response models ──────────────────────────────────────────────────

class InsertRequest(BaseModel):
    text:  str
    title: Optional[str] = "Untitled"

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5

class AskRequest(BaseModel):
    question: str
    top_k:    Optional[int] = 5


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "message": "Vectora API is running 🚀",
        "docs": "/docs",
        "version": "2.0.0",
    }


@app.get("/info")
def info():
    """Return runtime info: doc count and active index backend."""
    return {
        "documents_stored": store.count(),
        "index_backend": engine.backend_name,
        "allowed_origins": ALLOWED_ORIGINS,
        "auth_enabled": bool(API_KEY),
    }


@app.post("/insert")
async def insert_document(req: InsertRequest):
    """
    Split text → embed each chunk → persist to SQLite store.
    The search index is rebuilt on the next query automatically.
    """
    try:
        chunks = _split_into_chunks(req.text)
        ids = []
        for i, chunk in enumerate(chunks):
            embedding = get_embedding(chunk)
            doc_id = store.add(
                text=chunk,
                embedding=embedding,
                metadata={"title": req.title, "chunk_index": i},
            )
            ids.append(doc_id)
        return {
            "status": "ok",
            "chunks_stored": len(ids),
            "ids": ids,
            "title": req.title,
        }
    except Exception as exc:
        logger.exception("Insert failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/search")
async def search_documents(req: SearchRequest):
    """
    Smart semantic search:
      1. Embed query → search local store with the active index (FLAT/KDTree/HNSW).
      2. If top result score ≥ RELEVANCE_THRESHOLD → return local results.
      3. Otherwise → fall back to DuckDuckGo.
      4. Embed web hits, compute their real cosine scores, auto-store them.
    """
    try:
        query_embedding = get_embedding(req.query)
        all_docs = store.get_all()
        results  = engine.search(query_embedding, all_docs, top_k=req.top_k)

        if is_relevant(results):
            return {"query": req.query, "results": results, "source": "local"}

        # ── Web fallback ───────────────────────────────────────────────────────
        web_hits = fetch_web_results(req.query, max_results=req.top_k)
        if not web_hits:
            if results:
                return {"query": req.query, "results": results, "source": "local"}
            return {
                "query": req.query, "results": [],
                "source": "none", "note": "No results found locally or on the web.",
            }

        # Embed each web hit, store it, then compute its real cosine score
        web_results = []
        for i, hit in enumerate(web_hits):
            try:
                emb = get_embedding(hit["text"])
                # Real cosine score instead of hard-coded 1.0
                from search import cosine_similarity
                score = cosine_similarity(query_embedding, emb)
                store.add(
                    text=hit["text"],
                    embedding=emb,
                    metadata={
                        "title": hit["title"],
                        "chunk_index": 0,
                        "source": "web",
                        "url": hit.get("url", ""),
                        "query": req.query,
                    },
                )
                web_results.append({
                    "id":    f"web-{i}",
                    "text":  hit["text"],
                    "score": round(score, 4),
                    "metadata": {
                        "title":       hit["title"],
                        "chunk_index": 0,
                        "source":      "web",
                        "url":         hit.get("url", ""),
                    },
                })
            except Exception:
                logger.warning("Failed to embed/store web result %d", i, exc_info=True)

        web_results.sort(key=lambda r: r["score"], reverse=True)
        return {
            "query": req.query, "results": web_results, "source": "web",
            "note": "Results fetched from the web and saved to your library.",
        }

    except Exception as exc:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask")
async def ask_question(req: AskRequest):
    """
    Full RAG pipeline: embed → retrieve → generate.
    Falls back to general-knowledge answer when the store is empty.
    """
    try:
        query_embedding = get_embedding(req.question)
        all_docs = store.get_all()
        results  = engine.search(query_embedding, all_docs, top_k=req.top_k)

        if not results:
            answer = await direct_answer(req.question)
            return {"answer": answer, "sources": []}

        answer = await generate_answer(
            question=req.question,
            context_chunks=[r["text"] for r in results],
        )
        return {"answer": answer, "sources": results}

    except Exception as exc:
        logger.exception("Ask failed")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/documents")
def list_documents():
    """Return all stored document metadata (no embedding vectors)."""
    return {"documents": store.list_all()}


@app.delete("/documents")
def clear_documents():
    """Delete all stored documents and reset the index."""
    store.clear()
    return {"status": "cleared"}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _split_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """
    Split text into overlapping chunks (~chunk_size chars).
    Tries to break at sentence boundaries for cleaner context.
    """
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    chunks, start = [], 0
    while start < len(text):
        end   = start + chunk_size
        chunk = text[start:end]
        if end < len(text):
            last_period = chunk.rfind(". ")
            if last_period > chunk_size // 2:
                chunk = chunk[: last_period + 1]
                end   = start + last_period + 1
        chunks.append(chunk.strip())
        start = end - overlap

    return [c for c in chunks if c]


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
