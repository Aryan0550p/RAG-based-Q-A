"""
Hybrid Retriever: Dense (FAISS/Chroma) + Sparse (BM25) + Cross-Encoder Reranking.
This 3-stage retrieval is what production RAG systems use.
"""

import numpy as np
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.config import (
    TOP_K, RERANK_TOP_K,
    BM25_WEIGHT, DENSE_WEIGHT,
    RERANKER_MODEL, USE_ONNX_ACCELERATION,
)
from src.vectorstore import EmbeddingEngine, FAISSStore, ChromaStore


# =============================================================
# BM25 Sparse Retriever
# =============================================================
class BM25Retriever:
    """BM25 sparse keyword retriever."""

    def __init__(self, documents: List[Document]):
        self.documents = documents
        # Tokenize documents for BM25
        tokenized = [doc.page_content.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized)
        print(f"  ✓ BM25: Indexed {len(documents)} chunks")

    def search(self, query: str, top_k: int = TOP_K) -> List[Tuple[Document, float]]:
        """Search using BM25 keyword matching."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.documents[idx], float(scores[idx])))
        return results


# =============================================================
# Cross-Encoder Reranker
# =============================================================
class CrossEncoderReranker:
    """Rerank retrieved documents using a cross-encoder model."""

    def __init__(self, model_name: str = RERANKER_MODEL, use_onnx: bool = True):
        from sentence_transformers import CrossEncoder
        print(f"Loading reranker: {model_name}...")
        if use_onnx:
            try:
                self.model = CrossEncoder(model_name, backend='onnx')
                print("  ✓ Reranker loaded with ONNX backend (faster CPU inference)")
            except Exception as e:
                print(f"  ⚠ ONNX backend failed: {e}")
                print("  ✓ Falling back to PyTorch backend")
                self.model = CrossEncoder(model_name)
                print(f"  ✓ Reranker loaded")
        else:
            self.model = CrossEncoder(model_name)
            print(f"  ✓ Reranker loaded")

    def rerank(
        self,
        query: str,
        documents: List[Tuple[Document, float]],
        top_k: int = RERANK_TOP_K,
    ) -> List[Tuple[Document, float]]:
        """Rerank documents by cross-encoder relevance score."""
        if not documents:
            return []

        # Create query-document pairs
        pairs = [(query, doc.page_content) for doc, _ in documents]
        scores = self.model.predict(pairs)

        # Sort by reranker score
        reranked = sorted(
            zip([doc for doc, _ in documents], scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [(doc, float(score)) for doc, score in reranked[:top_k]]


# =============================================================
# Hybrid Retriever (Dense + Sparse + Rerank)
# =============================================================
class HybridRetriever:
    """
    3-Stage Retrieval Pipeline:
    1. Dense search (FAISS/ChromaDB embeddings)
    2. Sparse search (BM25 keyword matching)
    3. Score fusion → Cross-encoder reranking → Top-K
    """

    def __init__(
        self,
        dense_store: "FAISSStore | ChromaStore",
        documents: List[Document],
        use_reranker: bool = True,
        bm25_weight: float = BM25_WEIGHT,
        dense_weight: float = DENSE_WEIGHT,
    ):
        self.dense_store = dense_store
        self.bm25 = BM25Retriever(documents)
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.reranker = CrossEncoderReranker(use_onnx=USE_ONNX_ACCELERATION) if use_reranker else None

    def _normalize_scores(self, results: List[Tuple[Document, float]]) -> List[Tuple[Document, float]]:
        """Min-max normalize scores to [0, 1]."""
        if not results:
            return []
        scores = [s for _, s in results]
        min_s, max_s = min(scores), max(scores)
        if max_s - min_s < 1e-8:
            return [(doc, 1.0) for doc, _ in results]
        return [(doc, (s - min_s) / (max_s - min_s)) for doc, s in results]

    def _fuse_results(
        self,
        dense_results: List[Tuple[Document, float]],
        sparse_results: List[Tuple[Document, float]],
        top_k: int,
    ) -> List[Tuple[Document, float]]:
        """Fuse dense and sparse results using weighted score combination."""
        # Normalize both score sets
        dense_norm = self._normalize_scores(dense_results)
        sparse_norm = self._normalize_scores(sparse_results)

        # Build score map by content hash
        score_map = {}  # content_hash → (doc, combined_score)

        for doc, score in dense_norm:
            key = doc.metadata.get("content_hash", doc.page_content[:100])
            if key not in score_map:
                score_map[key] = [doc, 0.0]
            score_map[key][1] += self.dense_weight * score

        for doc, score in sparse_norm:
            key = doc.metadata.get("content_hash", doc.page_content[:100])
            if key not in score_map:
                score_map[key] = [doc, 0.0]
            score_map[key][1] += self.bm25_weight * score

        # Sort by combined score
        fused = sorted(score_map.values(), key=lambda x: x[1], reverse=True)
        return [(doc, score) for doc, score in fused[:top_k]]

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K,
        rerank_top_k: int = RERANK_TOP_K,
        use_reranker: Optional[bool] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Full retrieval pipeline:
        1. Dense search → top_k * 2 candidates
        2. BM25 search → top_k * 2 candidates
        3. Score fusion → top_k
        4. (Optional) Cross-encoder rerank → rerank_top_k
        """
        # Stage 1: Dense retrieval
        dense_results = self.dense_store.search(query, top_k=top_k * 2)

        # Stage 2: Sparse retrieval
        sparse_results = self.bm25.search(query, top_k=top_k * 2)

        # Stage 3: Score fusion
        fused = self._fuse_results(dense_results, sparse_results, top_k=top_k)

        # Stage 4: Reranking
        should_rerank = use_reranker if use_reranker is not None else (self.reranker is not None)
        if should_rerank and self.reranker:
            return self.reranker.rerank(query, fused, top_k=rerank_top_k)

        return fused[:rerank_top_k]

    def retrieve_simple(self, query: str, top_k: int = TOP_K) -> List[Tuple[Document, float]]:
        """Simple dense-only retrieval (no BM25, no reranking)."""
        return self.dense_store.search(query, top_k=top_k)


if __name__ == "__main__":
    print("Retriever module loaded. Use HybridRetriever for full pipeline.")
