from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "data" / "sample.pdf"
CHROMA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "course_docs"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 100


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def ingest_pdf(pdf_path: Path = PDF_PATH) -> None:
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at {pdf_path}. Put a PDF at data/sample.pdf first."
        )

    reader = PdfReader(str(pdf_path))
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        for chunk_idx, chunk in enumerate(chunk_text(raw_text)):
            ids.append(f"doc_p{page_num}_c{chunk_idx}")
            documents.append(chunk)
            metadatas.append({"page": page_num, "source": pdf_path.name})

    if not ids:
        raise ValueError(
            "No selectable text found in the PDF. Use a text-based PDF, not scanned images."
        )

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=DefaultEmbeddingFunction(),
    )

    for i in range(0, len(ids), BATCH_SIZE):
        collection.upsert(
            ids=ids[i : i + BATCH_SIZE],
            documents=documents[i : i + BATCH_SIZE],
            metadatas=metadatas[i : i + BATCH_SIZE],
        )

    print(f"PDF: {pdf_path.name} ({len(reader.pages)} pages)")
    print(f"Upserted {len(ids)} chunks into '{COLLECTION_NAME}'")
    print(f"Total chunks in DB: {collection.count()}")


if __name__ == "__main__":
    ingest_pdf()
