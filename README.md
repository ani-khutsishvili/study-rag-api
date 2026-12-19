# study-rag-api

Grounded Retrieval-Augmented Generation (RAG) API and minimal web UI for page-cited Q&A over a local public PDF.

## Stack & Pipeline

1. **Ingestion (`src/ingest.py`)** — Page-aware PDF chunking with `pypdf` (1,000-character chunks, 200-character overlap) into a persistent ChromaDB cosine HNSW store using local `all-MiniLM-L6-v2` ONNX embeddings and deterministic `upsert()` IDs.
2. **Retrieval & Grounded Generation (`src/rag.py`)** — Top-4 cosine retrieval with Gemini (`gemini-3.8-flash`) via the `google-genai` SDK, inline `[Page X]` citations, prompt-injection defense, exact out-of-context refusal, and retries on transient 5xx API errors.
3. **Evaluation (`src/evaluate.py`)** — Reproducible Hit@4, citation, and refusal benchmark driven by `data/eval_questions.json` (`eval_results.json`).
4. **API & UI (`app/main.py`, `static/index.html`)** — FastAPI (`/`, `/health`, `/ask`) with Pydantic schemas and a zero-dependency frontend highlighting `[Page X]` citations and source excerpts.

## Evaluation Results

| Metric | Measured Value |
| :--- | :--- |
| Indexed pages | 30 |
| Indexed chunks | 123 |
| Answerable evaluation questions | 8 |
| Retrieval Hit@4 | 6/8 (75.0%) |
| Answers with `[Page X]` citations | 6/8 (75.0%) |
| Unanswerable questions refused | 2/2 (100.0%) |
| Generation model | `gemini-3.8-flash` |
| Measured (UTC) | 2026-12-19 08:24:21 |

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY to .env and place a public non-sensitive PDF at data/sample.pdf
python -m src.ingest
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Security & Privacy

- Only public, non-sensitive PDFs should be placed in `data/`.
- `.env`, `chroma_db/`, `.venv/`, and `__pycache__/` are excluded via `.gitignore`.
