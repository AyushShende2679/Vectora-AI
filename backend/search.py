"""
search.py — Vector similarity search with multiple index backends.

Index options
─────────────
  FLAT   – O(n) brute-force cosine (original behaviour, always available)
  KDTREE – scipy KDTree on L2-normalised vectors (fast for low dims, ~100-1000 docs)
  HNSW   – hnswlib HNSW graph index (sub-linear ANN, best for large stores)

The index is rebuilt lazily whenever the document store grows.
"""

import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Index-backend selection ────────────────────────────────────────────────────
# Set INDEX_BACKEND env var to "flat", "kdtree", or "hnsw".
# Defaults to "hnsw" when hnswlib is installed, otherwise "kdtree",
# otherwise "flat".
def _default_backend() -> str:
    pref = os.getenv("INDEX_BACKEND", "").lower()
    if pref in ("flat", "kdtree", "hnsw"):
        return pref
    try:
        import hnswlib  # noqa: F401
        return "hnsw"
    except ImportError:
        pass
    try:
        import scipy  # noqa: F401
        return "kdtree"
    except ImportError:
        pass
    return "flat"


# ── Cosine similarity (used by FLAT and as a re-rank step) ─────────────────────

def cosine_similarity(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        logger.warning("Dimension mismatch (%d vs %d) in cosine_similarity", len(a), len(b))
        return 0.0
    dot  = sum(x * y for x, y in zip(a, b))
    na   = math.sqrt(sum(x * x for x in a))
    nb   = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ── Index classes ──────────────────────────────────────────────────────────────

class FlatIndex:
    """Brute-force cosine scan — always correct, O(n) per query."""

    name = "FLAT"

    def __init__(self):
        self._docs: List[Dict] = []

    def build(self, docs: List[Dict]):
        self._docs = docs

    def query(self, vec: List[float], top_k: int) -> List[Tuple[int, float]]:
        scores = [
            (i, cosine_similarity(vec, d["embedding"]))
            for i, d in enumerate(self._docs)
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    @property
    def size(self) -> int:
        return len(self._docs)


class KDTreeIndex:
    """
    scipy KDTree on L2-normalised embeddings.

    KDTree stores points in Euclidean space; for unit vectors the
    Euclidean distance maps directly to cosine distance:
        cosine_sim = 1 - (euclidean² / 2)

    Works best when dim ≤ ~20–50; for higher dims the tree degenerates
    toward brute-force anyway, but scipy's implementation is still faster
    than a pure-Python loop.
    """

    name = "KDTREE"

    def __init__(self):
        self._tree = None
        self._docs: List[Dict] = []

    def build(self, docs: List[Dict]):
        try:
            from scipy.spatial import KDTree
            import numpy as np
        except ImportError:
            raise RuntimeError("scipy and numpy are required for KDTree index. "
                               "Run: pip install scipy numpy")

        self._docs = docs
        if not docs:
            self._tree = None
            return

        vecs = np.array([d["embedding"] for d in docs], dtype="float32")
        # Normalise rows to unit length so L2 ≡ cosine distance
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vecs = vecs / norms
        self._tree = KDTree(vecs)
        logger.debug("KDTree built on %d vectors (dim=%d)", len(docs), vecs.shape[1])

    def query(self, vec: List[float], top_k: int) -> List[Tuple[int, float]]:
        if self._tree is None or not self._docs:
            return []
        try:
            import numpy as np
        except ImportError:
            raise RuntimeError("numpy is required for KDTree index")

        q = np.array(vec, dtype="float32")
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm

        k = min(top_k, len(self._docs))
        dists, idxs = self._tree.query(q, k=k)
        results = []
        for dist, idx in zip(dists, idxs):
            # Convert Euclidean distance of unit vectors → cosine similarity
            cos_sim = max(0.0, 1.0 - (float(dist) ** 2) / 2.0)
            results.append((int(idx), cos_sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    @property
    def size(self) -> int:
        return len(self._docs)


class HNSWIndex:
    """
    hnswlib Hierarchical Navigable Small World graph.

    O(log n) approximate nearest-neighbour search.
    Excellent for stores with thousands of documents.

    Parameters (tunable via env vars):
      HNSW_M            – number of bi-directional links per element (default 16)
      HNSW_EF_CONSTRUCT – build-time search width (default 200)
      HNSW_EF_SEARCH    – query-time search width (default 50)
    """

    name = "HNSW"

    def __init__(self):
        self._index = None
        self._docs: List[Dict] = []
        self._dim: Optional[int] = None

    def build(self, docs: List[Dict]):
        try:
            import hnswlib
        except ImportError:
            raise RuntimeError("hnswlib is required for HNSW index. "
                               "Run: pip install hnswlib")

        self._docs = docs
        if not docs:
            self._index = None
            return

        dim = len(docs[0]["embedding"])
        self._dim = dim

        M            = int(os.getenv("HNSW_M", "16"))
        ef_construct = int(os.getenv("HNSW_EF_CONSTRUCT", "200"))
        ef_search    = int(os.getenv("HNSW_EF_SEARCH", "50"))

        index = hnswlib.Index(space="cosine", dim=dim)
        index.init_index(max_elements=max(len(docs), 1024),
                         ef_construction=ef_construct, M=M)
        index.set_ef(ef_search)

        import numpy as np
        vecs = np.array([d["embedding"] for d in docs], dtype="float32")
        ids  = list(range(len(docs)))
        index.add_items(vecs, ids)

        self._index = index
        logger.debug("HNSW index built on %d vectors (dim=%d, M=%d)", len(docs), dim, M)

    def query(self, vec: List[float], top_k: int) -> List[Tuple[int, float]]:
        if self._index is None or not self._docs:
            return []
        try:
            import numpy as np
        except ImportError:
            raise RuntimeError("numpy required for HNSW index")

        q   = np.array([vec], dtype="float32")
        k   = min(top_k, len(self._docs))
        labels, distances = self._index.knn_query(q, k=k)
        results = []
        for idx, dist in zip(labels[0], distances[0]):
            # hnswlib cosine space returns 1 - cosine_similarity as distance
            cos_sim = max(0.0, 1.0 - float(dist))
            results.append((int(idx), cos_sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    @property
    def size(self) -> int:
        return len(self._docs)


# ── Unified search engine ──────────────────────────────────────────────────────

class VectorSearchEngine:
    """
    Wraps one of the three index backends and exposes a single `search` method.

    The index is rebuilt whenever new documents are added (detected by comparing
    the store's document count against the last-built count).
    """

    def __init__(self):
        backend = _default_backend()
        self._backend_name = backend
        self._index = self._make_index(backend)
        self._last_built_size = 0
        logger.info("VectorSearchEngine initialised with %s backend", self._index.name)

    def _make_index(self, name: str):
        if name == "hnsw":
            return HNSWIndex()
        if name == "kdtree":
            return KDTreeIndex()
        return FlatIndex()

    def _rebuild_if_stale(self, docs: List[Dict]):
        if len(docs) != self._last_built_size:
            logger.debug(
                "Rebuilding %s index (was %d, now %d docs)",
                self._index.name, self._last_built_size, len(docs),
            )
            self._index.build(docs)
            self._last_built_size = len(docs)

    def search(
        self,
        query_embedding: List[float],
        docs: List[Dict],
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Return up to *top_k* results with score ≥ *score_threshold*.

        Each result:
          { "id": str, "text": str, "score": float, "metadata": dict }
        """
        if not docs:
            return []

        self._rebuild_if_stale(docs)

        raw = self._index.query(query_embedding, top_k)
        results = []
        for idx, score in raw:
            if score < score_threshold:
                continue
            doc = docs[idx]
            results.append({
                "id":       doc["id"],
                "text":     doc["text"],
                "score":    round(score, 4),
                "metadata": doc.get("metadata", {}),
            })
        return results

    @property
    def backend_name(self) -> str:
        return self._index.name
