# Vectora  — AI Vector Search

A self-contained local RAG (Retrieval-Augmented Generation) app.  
Embed documents, search them semantically, and ask AI questions over your own content.

---

## What's new in Vectora

| Fix | Detail |
|-----|--------|
| **Persistent storage** | Documents now survive restarts — SQLite on disk instead of in-memory list |
| **KD-Tree index** | `scipy.spatial.KDTree` — fast for smaller stores |
| **HNSW index** | `hnswlib` — sub-linear approximate nearest-neighbour for large stores |
| **Real web scores** | Web fallback results now get actual cosine scores instead of hard-coded `1.0` |
| **API key auth** | Set `API_KEY=` in `.env` to protect the backend with a Bearer token |
| **CORS restricted** | Configurable via `ALLOWED_ORIGINS` — no more wildcard in production |
| **Shutdown hook** | SQLite connection is closed cleanly on server stop |
| **`.gitignore`** | `venv/`, `.env`, `*.db` excluded from version control |
| **Dimension warning** | Switching embedding providers mid-session now logs a clear warning |
| **Dead code removed** | `format_as_chunks()` in `web_search.py` was unused — removed |

---

## Project structure

```
vectora/
├── backend/
│   ├── main.py          ← FastAPI app, endpoints, CORS, auth middleware
│   ├── embedding.py     ← OpenAI / Gemini / Dummy embedding providers
│   ├── search.py        ← FLAT / KDTree / HNSW index backends
│   ├── rag.py           ← RAG pipeline (OpenAI / Gemini / fallback)
│   ├── storage.py       ← SQLite-backed DocumentStore
│   ├── web_search.py    ← DuckDuckGo fallback
│   ├── requirements.txt
│   └── .env.example     ← copy to .env and fill in your keys
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── .gitignore
├── start.bat            ← Windows launcher
└── README.md
```

---

## Quick start

### 1. Install dependencies

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY or GEMINI_API_KEY
```

### 3. Run

```bash
# Windows — double-click start.bat
# Manual:
python main.py              # backend on :8000
python -m http.server 8080  # frontend on :8080 (from /frontend)
```

Open **http://localhost:8080** in your browser.

---

## Choosing an index backend

Set `INDEX_BACKEND` in `.env`:

| Value | Best for | Notes |
|-------|----------|-------|
| `hnsw` | Large stores (1 000 + docs) | Default when `hnswlib` is installed |
| `kdtree` | Medium stores (~100–1 000) | Default when only `scipy` available |
| `flat` | Tiny stores / debugging | Always available, pure Python |

HNSW tuning knobs: `HNSW_M`, `HNSW_EF_CONSTRUCT`, `HNSW_EF_SEARCH` (see `.env.example`).

---

## API reference

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Health check |
| `GET`  | `/info` | Runtime info (doc count, active index) |
| `POST` | `/insert` | Embed & store a document |
| `POST` | `/search` | Semantic search (local + web fallback) |
| `POST` | `/ask` | RAG question answering |
| `GET`  | `/documents` | List all stored chunks |
| `DELETE` | `/documents` | Clear all stored chunks |

Interactive docs: **http://localhost:8000/docs**

---

## Security notes

- **Never commit `.env`** — it's in `.gitignore`.  
- Set `API_KEY=<long-random-string>` in `.env` if you expose the backend on a network.  
- Set `ALLOWED_ORIGINS` to your exact frontend URL in production.
