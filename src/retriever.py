"""Transcript ingestion and persistent Chroma retrieval.

Paths are anchored to the repository root so commands work from any cwd.
An existing but empty Chroma directory is treated as an uninitialized store,
not as a successfully ingested database.
"""
from __future__ import annotations

import re
from pathlib import Path

from fastembed import TextEmbedding
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "chroma_store"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class FastEmbedWrapper:
    """LangChain-compatible adapter around FastEmbed."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [embedding.tolist() for embedding in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.query_embed(text)).tolist()


def load_transcripts() -> list[Document]:
    """Read VTT files, discard timestamps/cue IDs, and retain session metadata."""
    docs: list[Document] = []
    for path in sorted(DATA_DIR.glob("*.vtt")):
        lines: list[str] = []
        with path.open("r", encoding="utf-8-sig") as file:
            for raw_line in file:
                line = raw_line.strip()
                if not line or line == "WEBVTT" or "-->" in line or line.isdigit():
                    continue
                lines.append(line)

        text = " ".join(lines)
        match = re.search(r"Session[ _]*(\d+)", path.stem, flags=re.IGNORECASE)
        session = match.group(1) if match else path.stem
        if text:
            docs.append(Document(page_content=text, metadata={"session": session, "source": path.name}))
    return docs


def load_store(force_rebuild: bool = False) -> Chroma:
    """Load a populated persistent store or ingest transcripts when it is empty."""
    embeddings = FastEmbedWrapper()
    store: Chroma | None = None

    if DB_DIR.exists() and not force_rebuild:
        store = Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)
        # Chroma creates a collection even when no documents have been ingested.
        if store._collection.count() > 0:
            return store

    documents = load_transcripts()
    if not documents:
        raise ValueError(f"No transcript text found. Add .vtt files to: {DATA_DIR}")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(documents)
    if not chunks:
        raise ValueError("Transcript files contained no indexable text.")

    if force_rebuild and DB_DIR.exists():
        import shutil
        shutil.rmtree(DB_DIR)
    elif store is not None:
        # Reuse the empty collection rather than creating a second collection.
        store.add_documents(chunks)
        return store

    DB_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
    )


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 5})


if __name__ == "__main__":
    retriever = build_retriever()
    for result in retriever.invoke("what is regression testing?"):
        print(
            f"[Session {result.metadata.get('session', 'unknown')}] "
            f"{result.page_content[:150]}...\n"
        )
