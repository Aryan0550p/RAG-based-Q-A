"""
Document Ingestion Pipeline.
Loads PDFs, DOCX, TXT, MD, HTML → extracts text → chunks with overlap.
"""

import hashlib
import re
from pathlib import Path
from typing import List, Dict, Optional

from langchain_core.documents import Document

from src.config import (
    DOCUMENTS_DIR, SUPPORTED_EXTENSIONS,
    CHUNK_SIZE, CHUNK_OVERLAP, SEPARATOR,
)


# =============================================================
# Lightweight Recursive Text Splitter (no transformers dep)
# =============================================================
class RecursiveTextSplitter:
    """Drop-in replacement for LangChain's RecursiveCharacterTextSplitter.
    Avoids pulling in transformers/torch just for text splitting."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: List[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using the separator hierarchy."""
        final_chunks: List[str] = []
        separator = separators[-1]

        for sep in separators:
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                break

        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        good_splits: List[str] = []
        for piece in splits:
            if len(piece) < self.chunk_size:
                good_splits.append(piece)
            else:
                if good_splits:
                    merged = self._merge(good_splits, separator)
                    final_chunks.extend(merged)
                    good_splits = []
                if len(separators) > 1:
                    remaining_seps = [s for s in separators if s != separator]
                    sub_chunks = self._split_text(piece, remaining_seps)
                    final_chunks.extend(sub_chunks)
                else:
                    final_chunks.append(piece)

        if good_splits:
            merged = self._merge(good_splits, separator)
            final_chunks.extend(merged)

        return final_chunks

    def _merge(self, splits: List[str], separator: str) -> List[str]:
        """Merge small splits into chunks ≤ chunk_size with overlap."""
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for piece in splits:
            piece_len = len(piece)
            sep_len = len(separator) if current else 0
            if current_len + piece_len + sep_len > self.chunk_size and current:
                chunk_text = separator.join(current)
                if chunk_text.strip():
                    chunks.append(chunk_text)
                # Keep overlap from end of current
                while current and current_len > self.chunk_overlap:
                    removed = current.pop(0)
                    current_len -= len(removed) + len(separator)
            current.append(piece)
            current_len += piece_len + sep_len

        if current:
            chunk_text = separator.join(current)
            if chunk_text.strip():
                chunks.append(chunk_text)

        return chunks

    def split_text(self, text: str) -> List[str]:
        return self._split_text(text, self.separators)

    def create_documents(
        self, texts: List[str], metadatas: List[Dict] | None = None,
    ) -> List[Document]:
        documents: List[Document] = []
        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas else {}
            for chunk in self.split_text(text):
                documents.append(Document(page_content=chunk, metadata=meta.copy()))
        return documents


# =============================================================
# Document Loaders
# =============================================================
def load_pdf(file_path: Path) -> str:
    """Extract text from PDF using PyMuPDF."""
    import fitz  # pymupdf
    text_parts = []
    with fitz.open(str(file_path)) as doc:
        for page_num, page in enumerate(doc):
            page_text = page.get_text("text")
            if page_text.strip():
                text_parts.append(f"[Page {page_num + 1}]\n{page_text}")
    return "\n\n".join(text_parts)


def load_docx(file_path: Path) -> str:
    """Extract text from DOCX."""
    from docx import Document as DocxDocument
    doc = DocxDocument(str(file_path))
    return "\n\n".join(para.text for para in doc.paragraphs if para.text.strip())


def load_text(file_path: Path) -> str:
    """Load plain text, markdown, or HTML."""
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    if file_path.suffix == ".html":
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(text, "html.parser")
        return soup.get_text(separator="\n\n", strip=True)
    return text


LOADER_MAP = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".html": load_text,
}


def load_document(file_path: Path) -> Optional[str]:
    """Load a single document based on file extension."""
    ext = file_path.suffix.lower()
    loader = LOADER_MAP.get(ext)
    if loader is None:
        print(f"  ⚠ Unsupported format: {ext} — skipping {file_path.name}")
        return None
    try:
        return loader(file_path)
    except Exception as e:
        print(f"  ✗ Error loading {file_path.name}: {e}")
        return None


# =============================================================
# Text Chunking
# =============================================================
def create_text_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> RecursiveTextSplitter:
    """Create a recursive text splitter with sensible defaults."""
    return RecursiveTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_text(
    text: str,
    metadata: Dict,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """Split text into overlapping chunks with metadata."""
    splitter = create_text_splitter(chunk_size, chunk_overlap)
    chunks = splitter.create_documents(
        texts=[text],
        metadatas=[metadata],
    )
    # Add chunk index and content hash to each chunk
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_total"] = len(chunks)
        chunk.metadata["content_hash"] = hashlib.md5(
            chunk.page_content.encode()
        ).hexdigest()[:12]
    return chunks


# =============================================================
# Full Ingestion Pipeline
# =============================================================
def ingest_documents(
    directory: Path = DOCUMENTS_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    verbose: bool = True,
) -> List[Document]:
    """
    Full ingestion pipeline:
    1. Scan directory for supported files
    2. Load each document
    3. Chunk with overlap
    4. Return list of LangChain Document objects with metadata
    """
    all_chunks: List[Document] = []
    files = [
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        print(f"No supported documents found in {directory}")
        print(f"Supported formats: {SUPPORTED_EXTENSIONS}")
        return []

    if verbose:
        print(f"Found {len(files)} documents in {directory}")
        print(f"Chunk size: {chunk_size} | Overlap: {chunk_overlap}")
        print("-" * 50)

    for file_path in sorted(files):
        text = load_document(file_path)
        if text is None or len(text.strip()) < 10:
            continue

        metadata = {
            "source": file_path.name,
            "source_path": str(file_path),
            "file_type": file_path.suffix.lower(),
            "file_size_kb": round(file_path.stat().st_size / 1024, 1),
        }

        chunks = chunk_text(text, metadata, chunk_size, chunk_overlap)
        all_chunks.extend(chunks)

        if verbose:
            print(f"  ✓ {file_path.name}: {len(text):,} chars → {len(chunks)} chunks")

    if verbose:
        print("-" * 50)
        print(f"Total: {len(all_chunks)} chunks from {len(files)} documents")

    return all_chunks


def get_ingestion_stats(chunks: List[Document]) -> Dict:
    """Get statistics about ingested documents."""
    if not chunks:
        return {"total_chunks": 0, "total_documents": 0}

    sources = set(c.metadata.get("source", "unknown") for c in chunks)
    lengths = [len(c.page_content) for c in chunks]

    return {
        "total_chunks": len(chunks),
        "total_documents": len(sources),
        "sources": sorted(sources),
        "avg_chunk_length": round(sum(lengths) / len(lengths)),
        "min_chunk_length": min(lengths),
        "max_chunk_length": max(lengths),
    }


# =============================================================
# CLI Entry Point
# =============================================================
if __name__ == "__main__":
    import json

    print("=" * 60)
    print("Document Ingestion Pipeline")
    print("=" * 60)

    chunks = ingest_documents()
    stats = get_ingestion_stats(chunks)
    print(f"\n{json.dumps(stats, indent=2)}")

    if chunks:
        print(f"\nSample chunk:")
        print(f"  Content: {chunks[0].page_content[:200]}...")
        print(f"  Metadata: {chunks[0].metadata}")
