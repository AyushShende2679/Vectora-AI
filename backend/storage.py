"""
storage.py — SQLite-backed persistent document store.

Documents survive server restarts.  All embeddings are kept in memory
for fast iteration during search; SQLite is the source of truth on disk.

Schema
------
  documents(id TEXT PK, text TEXT, embedding TEXT, metadata TEXT)
  Embeddings are stored as JSON arrays; metadata as JSON objects.
"""

import json
import logging
import os
import sqlite3
import uuid
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Default database path  → vectora/backend/vectora.db
_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "vectora.db")


class DocumentStore:
    """
    Persistent store for embedded text chunks.

    Each entry shape:
    {
        "id":        str,         # UUID
        "text":      str,         # original chunk text
        "embedding": list[float], # vector (stored as JSON in SQLite)
        "metadata":  dict         # title, chunk_index, source, url, …
    }
    """

    def __init__(self, db_path: str = _DEFAULT_DB):
        self.db_path = db_path
        # check_same_thread=False is safe because FastAPI runs on a single
        # process; writes go through a single thread (the async event loop).
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")   # better write concurrency
        self._conn.execute("PRAGMA synchronous=NORMAL") # balance safety/speed
        self._create_table()
        # Warm up the in-memory list from disk
        self._documents: List[Dict[str, Any]] = self._load_all()
        logger.info("DocumentStore loaded %d documents from %s", len(self._documents), db_path)

    # ── Schema ─────────────────────────────────────────────────────────────────

    def _create_table(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id        TEXT PRIMARY KEY,
                text      TEXT NOT NULL,
                embedding TEXT NOT NULL,
                metadata  TEXT NOT NULL DEFAULT '{}'
            )
        """)
        self._conn.commit()

    # ── Internal loader ────────────────────────────────────────────────────────

    def _load_all(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT id, text, embedding, metadata FROM documents ORDER BY rowid"
        ).fetchall()
        return [
            {
                "id":        row[0],
                "text":      row[1],
                "embedding": json.loads(row[2]),
                "metadata":  json.loads(row[3]),
            }
            for row in rows
        ]

    # ── Write ──────────────────────────────────────────────────────────────────

    def add(self, text: str, embedding: List[float], metadata: dict = None) -> str:
        """Persist a single chunk, append to in-memory list, return its UUID."""
        doc_id = str(uuid.uuid4())
        meta   = metadata or {}
        self._conn.execute(
            "INSERT INTO documents (id, text, embedding, metadata) VALUES (?, ?, ?, ?)",
            (doc_id, text, json.dumps(embedding), json.dumps(meta)),
        )
        self._conn.commit()
        doc = {"id": doc_id, "text": text, "embedding": embedding, "metadata": meta}
        self._documents.append(doc)
        return doc_id

    # ── Read ───────────────────────────────────────────────────────────────────

    def get_all(self) -> List[Dict[str, Any]]:
        """Return all documents including embeddings (used internally by search)."""
        return self._documents

    def list_all(self) -> List[Dict[str, Any]]:
        """Return documents without embedding vectors (safe for API responses)."""
        return [
            {"id": d["id"], "text": d["text"][:200], "metadata": d["metadata"]}
            for d in self._documents
        ]

    def count(self) -> int:
        return len(self._documents)

    # ── Manage ─────────────────────────────────────────────────────────────────

    def clear(self):
        """Delete all documents from SQLite and in-memory list."""
        self._conn.execute("DELETE FROM documents")
        self._conn.commit()
        self._documents.clear()
        logger.info("DocumentStore cleared")

    def close(self):
        """Close the SQLite connection (call on application shutdown)."""
        self._conn.close()
