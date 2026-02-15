"""
RAG Chain: Orchestrates the full pipeline.
Ingestion → Retrieval → Generation with conversation memory.
"""

import time
from pathlib import Path
from typing import List, Optional, Generator, Tuple
from dataclasses import dataclass, field

from langchain_core.documents import Document

from src.config import (
    DATA_DIR, VECTOR_STORE_TYPE, TOP_K, RERANK_TOP_K, MAX_HISTORY,
)
from src.ingestion import ingest_documents, get_ingestion_stats
from src.vectorstore import EmbeddingEngine, create_vector_store
from src.retriever import HybridRetriever
from src.generator import create_generator, format_context
from src.cache import cache
from src.logger import rag_logger


# =============================================================
# Data Classes
# =============================================================
@dataclass
class RAGResponse:
    """Structured response from the RAG pipeline."""
    answer: str
    source_documents: List[Document]
    relevance_scores: List[float]
    retrieval_time: float  # seconds
    generation_time: float  # seconds
    total_time: float  # seconds

    @property
    def sources_summary(self) -> List[dict]:
        """Formatted source citations."""
        sources = []
        for doc, score in zip(self.source_documents, self.relevance_scores):
            sources.append({
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page_number", "N/A"),
                "relevance": round(score, 3),
                "preview": doc.page_content[:150] + "...",
            })
        return sources


@dataclass
class ConversationMemory:
    """Manages chat history for multi-turn conversations."""
    messages: List[dict] = field(default_factory=list)
    max_history: int = MAX_HISTORY

    def add_exchange(self, question: str, answer: str):
        """Add a Q&A exchange to memory."""
        self.messages.append({"role": "user", "content": question})
        self.messages.append({"role": "assistant", "content": answer})
        # Trim to max history (keep pairs)
        max_msgs = self.max_history * 2
        if len(self.messages) > max_msgs:
            self.messages = self.messages[-max_msgs:]

    def get_history(self) -> List[dict]:
        return self.messages.copy()

    def clear(self):
        self.messages = []

    @property
    def turn_count(self) -> int:
        return len(self.messages) // 2


# =============================================================
# RAG Chain
# =============================================================
class RAGChain:
    """
    Full RAG Pipeline:
    Documents → Chunks → Embeddings → Retrieve → Rerank → Generate → Answer
    """

    def __init__(
        self,
        llm_provider: Optional[str] = None,
        vector_store_type: str = VECTOR_STORE_TYPE,
        use_reranker: bool = True,
        use_hybrid: bool = True,
        enable_cache: bool = True,
    ):
        self.embedding_engine = EmbeddingEngine()
        self.vector_store = None
        self.retriever = None
        self.generator = None
        self.memory = ConversationMemory()
        self.documents = []
        self.chunks = []
        self.cache = cache if enable_cache else None
        self.logger = rag_logger

        # Config
        self._llm_provider = llm_provider
        self._vector_store_type = vector_store_type
        self._use_reranker = use_reranker
        self._use_hybrid = use_hybrid
        self._is_initialized = False
        self._enable_cache = enable_cache

    def _ensure_generator(self):
        """Lazily initialize the LLM generator on first query."""
        if self.generator is None:
            print("\nInitializing LLM generator...")
            self.generator = create_generator(provider=self._llm_provider)

    def ingest(
        self,
        data_dir: str = DATA_DIR,
        file_paths: Optional[List[str]] = None,
    ) -> dict:
        """
        Ingest documents: load, chunk, embed, and index.

        Args:
            data_dir: Directory containing documents.
            file_paths: Specific file paths to ingest (overrides data_dir).

        Returns:
            Ingestion statistics.
        """
        print("\n" + "=" * 60)
        print("  RAG Pipeline: Document Ingestion")
        print("=" * 60)
        t0 = time.time()

        # Step 1: Load & chunk
        if file_paths:
            from src.ingestion import load_document, chunk_text
            from pathlib import Path as P
            for fp in file_paths:
                fp_path = P(fp)
                text = load_document(fp_path)
                if text and len(text.strip()) >= 10:
                    metadata = {
                        "source": fp_path.name,
                        "source_path": str(fp_path),
                        "file_type": fp_path.suffix.lower(),
                    }
                    self.chunks.extend(chunk_text(text, metadata))
        else:
            self.chunks = ingest_documents(Path(data_dir))

        if not self.chunks:
            print("  ⚠ No documents found to ingest.")
            return {"status": "empty", "chunks": 0}

        # Step 2: Create vector store & embed
        print(f"\nEmbedding {len(self.chunks)} chunks...")
        self.vector_store = create_vector_store(
            store_type=self._vector_store_type,
            embedding_engine=self.embedding_engine,
        )
        self.vector_store.add_documents(self.chunks)

        # Step 3: Build retriever
        print("\nBuilding retriever...")
        if self._use_hybrid:
            self.retriever = HybridRetriever(
                dense_store=self.vector_store,
                documents=self.chunks,
                use_reranker=self._use_reranker,
            )
        else:
            self.retriever = None  # Will use simple dense search

        self._is_initialized = True
        elapsed = time.time() - t0

        # Log ingestion
        self.logger.log_ingestion(
            file_count=len(set(c.metadata.get('source', '') for c in self.chunks)),
            chunk_count=len(self.chunks),
            ingestion_time=elapsed,
            vector_store=self._vector_store_type,
            success=True
        )

        stats = get_ingestion_stats(self.chunks)
        stats["total_setup_time"] = round(elapsed, 2)
        print(f"\n  ✓ Pipeline ready in {elapsed:.1f}s")
        print(f"    Chunks: {stats['total_chunks']}, "
              f"Files: {stats['total_documents']}, "
              f"Retriever: {'Hybrid+Rerank' if self._use_hybrid else 'Dense-only'}")
        print("=" * 60)
        return stats

    def query(
        self,
        question: str,
        top_k: int = TOP_K,
        rerank_top_k: int = RERANK_TOP_K,
        use_memory: bool = True,
    ) -> RAGResponse:
        """
        Answer a question using the full RAG pipeline.

        Args:
            question: User's question.
            top_k: Number of documents for initial retrieval.
            rerank_top_k: Number of documents after reranking.
            use_memory: Whether to include conversation history.

        Returns:
            RAGResponse with answer, sources, and timing.
        """
        if not self._is_initialized:
            raise RuntimeError("Pipeline not initialized. Call ingest() first.")
        self._ensure_generator()

        total_start = time.time()
        cache_hit = False

        # Stage 0: Check cache
        if self._enable_cache and self.cache:
            # Create context key from all chunks (simplified)
            doc_context = "|".join([c.page_content[:100] for c in self.chunks[:5]])
            cached_response = self.cache.get_response(question, doc_context)
            if cached_response:
                cache_hit = True
                self.logger.info(f"Cache hit for question: {question[:50]}...")
                # Log cache hit
                self.logger.log_query(
                    question=question,
                    answer_length=len(cached_response['answer']),
                    retrieval_time=0,
                    generation_time=0,
                    total_time=time.time() - total_start,
                    sources_count=len(cached_response['source_documents']),
                    cache_hit=True
                )
                return RAGResponse(**cached_response)

        # Stage 1: Retrieve
        t0 = time.time()
        if self.retriever and self._use_hybrid:
            results = self.retriever.retrieve(
                query=question, top_k=top_k, rerank_top_k=rerank_top_k,
            )
        else:
            results = self.vector_store.search(question, top_k=rerank_top_k)
        retrieval_time = time.time() - t0

        docs = [doc for doc, _ in results]
        scores = [score for _, score in results]

        # Stage 2: Generate
        t0 = time.time()
        chat_history = self.memory.get_history() if use_memory else None
        try:
            answer = self.generator.generate(
                question=question,
                context_docs=docs,
                scores=scores,
                chat_history=chat_history if chat_history else None,
            )
            generation_time = time.time() - t0
            error = None
        except Exception as e:
            generation_time = time.time() - t0
            error = str(e)
            self.logger.log_error("generation_failed", str(e), {"question": question[:100]})
            raise

        total_time = time.time() - total_start

        # Update memory
        if use_memory:
            self.memory.add_exchange(question, answer)

        response = RAGResponse(
            answer=answer,
            source_documents=docs,
            relevance_scores=scores,
            retrieval_time=round(retrieval_time, 3),
            generation_time=round(generation_time, 3),
            total_time=round(total_time, 3),
        )

        # Cache the response
        if self._enable_cache and self.cache and not cache_hit:
            doc_context = "|".join([c.page_content[:100] for c in self.chunks[:5]])
            self.cache.set_response(question, doc_context, {
                'answer': answer,
                'source_documents': docs,
                'relevance_scores': scores,
                'retrieval_time': response.retrieval_time,
                'generation_time': response.generation_time,
                'total_time': response.total_time,
            })

        # Log the query
        self.logger.log_query(
            question=question,
            answer_length=len(answer),
            retrieval_time=retrieval_time,
            generation_time=generation_time,
            total_time=total_time,
            sources_count=len(docs),
            cache_hit=cache_hit,
            error=error
        )

        return response

    def query_stream(
        self,
        question: str,
        top_k: int = TOP_K,
        rerank_top_k: int = RERANK_TOP_K,
        use_memory: bool = True,
    ) -> Tuple[Generator[str, None, None], List[Document], List[float]]:
        """
        Stream answer tokens. Returns (token_generator, source_docs, scores).
        Useful for Streamlit's write_stream.
        """
        if not self._is_initialized:
            raise RuntimeError("Pipeline not initialized. Call ingest() first.")
        self._ensure_generator()

        total_start = time.time()

        # Stage 1: Retrieve with timing
        t0 = time.time()
        if self.retriever and self._use_hybrid:
            results = self.retriever.retrieve(
                query=question, top_k=top_k, rerank_top_k=rerank_top_k,
            )
        else:
            results = self.vector_store.search(question, top_k=rerank_top_k)
        retrieval_time = time.time() - t0

        docs = [doc for doc, _ in results]
        scores = [score for _, score in results]

        chat_history = self.memory.get_history() if use_memory else None

        # Create streaming generator with timing
        def stream_with_memory():
            generation_start = time.time()
            full_answer = []
            for token in self.generator.generate_stream(
                question=question,
                context_docs=docs,
                scores=scores,
                chat_history=chat_history if chat_history else None,
            ):
                full_answer.append(token)
                yield token
            
            # Store timing info as instance attributes after streaming completes
            generation_time = time.time() - generation_start
            total_time = time.time() - total_start
            
            self._last_retrieval_time = round(retrieval_time, 3)
            self._last_generation_time = round(generation_time, 3)
            self._last_total_time = round(total_time, 3)
            
            # Update memory after stream completes
            if use_memory:
                self.memory.add_exchange(question, "".join(full_answer))

        return stream_with_memory(), docs, scores

    def reset_memory(self):
        """Clear conversation history."""
        self.memory.clear()

    @property
    def is_ready(self) -> bool:
        return self._is_initialized

    @property
    def stats(self) -> dict:
        """Current pipeline statistics."""
        return {
            "initialized": self._is_initialized,
            "total_chunks": len(self.chunks),
            "vector_store": self._vector_store_type,
            "retriever": "hybrid" if self._use_hybrid else "dense",
            "reranker": self._use_reranker,
            "llm_provider": self._llm_provider,
            "conversation_turns": self.memory.turn_count,
        }


if __name__ == "__main__":
    print("RAG Chain module loaded. Use RAGChain class.")
    print("Example:")
    print("  chain = RAGChain(llm_provider='openai')")
    print("  chain.ingest('data/')")
    print("  response = chain.query('What is...?')")
    print("  print(response.answer)")
