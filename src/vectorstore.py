"""
Embedding models and Vector Store management.
Supports FAISS (in-memory, fast) and ChromaDB (persistent, metadata filtering).
"""

import numpy as np
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL, EMBEDDING_DIMENSION,
    CHROMA_PERSIST_DIR, FAISS_INDEX_DIR,
    USE_ONNX_ACCELERATION,
)


# =============================================================
# Embedding Wrapper
# =============================================================
class EmbeddingEngine:
    """Wrapper around sentence-transformers for consistent embedding."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, use_onnx: bool = True):
        self.model_name = model_name
        print(f"Loading embedding model: {model_name}...")
        if use_onnx:
            try:
                self.model = SentenceTransformer(model_name, backend='onnx')
                print("  ✓ Using ONNX backend (faster CPU inference)")
            except Exception as e:
                print(f"  ⚠ ONNX backend failed: {e}")
                print("  ✓ Falling back to PyTorch backend")
                self.model = SentenceTransformer(model_name)
        else:
            self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"  ✓ Loaded ({self.dimension}-dim embeddings)")

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Embed a list of texts. Returns numpy array (N, D)."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,  # for cosine similarity
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query. Returns numpy array (D,)."""
        return self.model.encode(
            query, normalize_embeddings=True
        )


# =============================================================
# FAISS Vector Store
# =============================================================
class FAISSStore:
    """FAISS-based vector store — fast in-memory similarity search."""

    def __init__(self, embedding_engine: EmbeddingEngine):
        import faiss
        self.embedding_engine = embedding_engine
        self.index = None
        self.documents: List[Document] = []
        self.faiss = faiss

    def add_documents(self, documents: List[Document]):
        """Embed and index documents."""
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_engine.embed_texts(texts)

        if self.index is None:
            # Use IndexFlatIP for cosine similarity (normalized vectors)
            self.index = self.faiss.IndexFlatIP(embeddings.shape[1])

        self.index.add(embeddings.astype(np.float32))
        self.documents.extend(documents)
        print(f"  ✓ FAISS: Indexed {len(documents)} chunks (total: {self.index.ntotal})")

    def search(self, query: str, top_k: int = 5) -> List[tuple]:
        """Search for similar documents. Returns [(doc, score), ...]."""
        if self.index is None or self.index.ntotal == 0:
            return []

        query_embedding = self.embedding_engine.embed_query(query)
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)

        scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents) and idx >= 0:
                results.append((self.documents[idx], float(score)))
        return results

    def save(self, path: Path = FAISS_INDEX_DIR):
        """Save FAISS index to disk."""
        import pickle
        path.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)
        print(f"  ✓ FAISS index saved to {path}")

    def load(self, path: Path = FAISS_INDEX_DIR):
        """Load FAISS index from disk."""
        import pickle
        self.index = self.faiss.read_index(str(path / "index.faiss"))
        with open(path / "documents.pkl", "rb") as f:
            self.documents = pickle.load(f)
        print(f"  ✓ FAISS index loaded: {self.index.ntotal} vectors")


# =============================================================
# ChromaDB Vector Store
# =============================================================
class ChromaStore:
    """ChromaDB-based vector store — persistent with metadata filtering."""

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        collection_name: str = "rag_documents",
        persist_dir: Path = CHROMA_PERSIST_DIR,
    ):
        import chromadb

        self.embedding_engine = embedding_engine
        self.collection_name = collection_name
        self.persist_dir = persist_dir

        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"  ✓ ChromaDB: collection '{collection_name}' "
              f"({self.collection.count()} existing docs)")

    def add_documents(self, documents: List[Document]):
        """Embed and store documents in ChromaDB."""
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_engine.embed_texts(texts)

        # Prepare for ChromaDB
        ids = []
        metadatas = []
        for i, doc in enumerate(documents):
            doc_id = doc.metadata.get("content_hash", str(i))
            ids.append(f"chunk_{doc_id}_{i}")
            # ChromaDB only supports str/int/float metadata values
            clean_meta = {
                k: str(v) if not isinstance(v, (str, int, float)) else v
                for k, v in doc.metadata.items()
            }
            metadatas.append(clean_meta)

        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
        )
        print(f"  ✓ ChromaDB: Added {len(documents)} chunks "
              f"(total: {self.collection.count()})")

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[dict] = None,
    ) -> List[tuple]:
        """Search with optional metadata filtering."""
        query_embedding = self.embedding_engine.embed_query(query)

        kwargs = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        docs_with_scores = []
        if results and results["documents"]:
            for text, meta, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                doc = Document(page_content=text, metadata=meta)
                score = 1 - distance  # ChromaDB returns distance, convert to similarity
                docs_with_scores.append((doc, score))

        return docs_with_scores

    def clear(self):
        """Delete all documents from the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"  ✓ ChromaDB: Collection '{self.collection_name}' cleared")


# =============================================================
# Factory
# =============================================================
def create_vector_store(
    store_type: str = "faiss",
    embedding_engine: Optional[EmbeddingEngine] = None,
    use_onnx: bool = USE_ONNX_ACCELERATION,
) -> "FAISSStore | ChromaStore":
    """Create a vector store by type."""
    if embedding_engine is None:
        embedding_engine = EmbeddingEngine(use_onnx=use_onnx)

    if store_type == "faiss":
        return FAISSStore(embedding_engine)
    elif store_type == "chroma":
        return ChromaStore(embedding_engine)
    else:
        raise ValueError(f"Unknown store type: {store_type}. Use 'faiss' or 'chroma'.")


if __name__ == "__main__":
    # Quick test
    engine = EmbeddingEngine()
    query_vec = engine.embed_query("What is pneumonia?")
    print(f"Query embedding shape: {query_vec.shape}")
    print(f"First 5 values: {query_vec[:5]}")
