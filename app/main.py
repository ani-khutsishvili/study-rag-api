"""FastAPI backend and static UI host for study-rag-api."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

from src.rag import ROOT_DIR, TOP_K, answer_question, get_collection_stats

logger = logging.getLogger("study_rag_api")
STATIC_DIR = ROOT_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"

app = FastAPI(
    title="Study RAG API",
    description="Page-cited Retrieval-Augmented Generation over a local PDF using ChromaDB and Gemini.",
    version="1.0.0",
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


class SourceItem(BaseModel):
    chunk_id: str
    page: int
    source: str
    distance: float
    similarity: float
    excerpt: str


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    cited_pages: list[int]
    model: str
    sources: list[SourceItem]


class HealthResponse(BaseModel):
    status: str
    collection: str
    chunks_indexed: int
    pages_indexed: int
    model: str
    gemini_api_key_configured: bool


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="static/index.html is missing.")
    return FileResponse(INDEX_FILE)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        stats = get_collection_stats()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return HealthResponse(status="ok", **stats)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    question = payload.question.strip()
    if len(question) < 3:
        raise HTTPException(status_code=400, detail="Question must be at least 3 characters.")

    try:
        result = answer_question(question, top_k=TOP_K)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except genai_errors.APIError as exc:
        logger.warning("Gemini API error: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Gemini API error. Check GEMINI_API_KEY, GEMINI_MODEL, or temporary demand/quota.",
        ) from exc
    except Exception as exc:
        logger.exception("Unhandled error in /ask")
        raise HTTPException(status_code=500, detail="Internal error while answering question.") from exc

    return AskResponse(**result)
