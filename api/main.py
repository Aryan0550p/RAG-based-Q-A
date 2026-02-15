"""
FastAPI REST API for RAG-based Document Q&A System.
Provides programmatic access to the RAG pipeline.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import json
import tempfile
from pathlib import Path
import asyncio

from src.rag_chain import RAGChain
from src.logger import rag_logger
from src.cache import cache

# Initialize FastAPI app
app = FastAPI(
    title="RAG Q&A API",
    description="REST API for document question-answering with RAG",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG chain instance
rag_chain: Optional[RAGChain] = None


# =============================================================
# Request/Response Models
# =============================================================
class InitializeRequest(BaseModel):
    """Request to initialize the RAG pipeline with documents."""
    data_dir: Optional[str] = Field(None, description="Directory containing documents")
    llm_provider: str = Field("ollama", description="LLM provider: 'openai' or 'ollama'")
    use_reranker: bool = Field(True, description="Enable cross-encoder reranking")
    use_hybrid: bool = Field(True, description="Enable hybrid retrieval (dense + sparse)")
    enable_cache: bool = Field(True, description="Enable query caching")


class QueryRequest(BaseModel):
    """Request to query the RAG system."""
    question: str = Field(..., description="User's question", min_length=1)
    session_id: Optional[str] = Field(None, description="Session ID for conversation tracking")
    top_k: int = Field(8, description="Number of documents to retrieve", ge=1, le=20)
    rerank_top_k: int = Field(4, description="Number of documents after reranking", ge=1, le=10)
    use_memory: bool = Field(True, description="Use conversation memory")
    streaming: bool = Field(False, description="Enable streaming response")


class QueryResponse(BaseModel):
    """Response from a query."""
    answer: str
    sources: List[Dict[str, Any]]
    timing: Dict[str, float]
    session_id: Optional[str] = None
    cache_hit: bool = False


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    initialized: bool
    cache_stats: Dict[str, int]
    stats: Optional[Dict[str, Any]] = None


# =============================================================
# API Endpoints
# =============================================================
@app.get("/", response_model=Dict[str, str])
async def root():
    """API root endpoint."""
    return {
        "message": "RAG Q&A API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with system stats."""
    cache_stats = cache.stats()
    
    return HealthResponse(
        status="healthy",
        initialized=rag_chain is not None and rag_chain.is_ready,
        cache_stats=cache_stats,
        stats=rag_chain.stats if rag_chain and rag_chain.is_ready else None
    )


@app.post("/initialize")
async def initialize(request: InitializeRequest, background_tasks: BackgroundTasks):
    """
    Initialize or re-initialize the RAG pipeline with documents.
    
    This endpoint loads documents, creates embeddings, and builds the retrieval index.
    """
    global rag_chain
    
    try:
        rag_logger.info(f"Initializing RAG pipeline with provider: {request.llm_provider}")
        
        # Create new RAG chain
        rag_chain = RAGChain(
            llm_provider=request.llm_provider,
            use_reranker=request.use_reranker,
            use_hybrid=request.use_hybrid,
            enable_cache=request.enable_cache
        )
        
        # Ingest documents
        if request.data_dir:
            stats = rag_chain.ingest(data_dir=request.data_dir)
        else:
            stats = rag_chain.ingest()  # Use default data directory
        
        return {
            "status": "success",
            "message": "RAG pipeline initialized successfully",
            "stats": stats
        }
    
    except Exception as e:
        rag_logger.log_error("initialization_failed", str(e))
        raise HTTPException(status_code=500, detail=f"Initialization failed: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the RAG system with a question.
    
    Returns an answer with source citations and timing information.
    """
    global rag_chain
    
    if rag_chain is None or not rag_chain.is_ready:
        raise HTTPException(
            status_code=400,
            detail="RAG pipeline not initialized. Call /initialize first."
        )
    
    try:
        # Check if streaming is requested
        if request.streaming:
            # For streaming, we'll return a different endpoint response
            raise HTTPException(
                status_code=400,
                detail="Use /query/stream endpoint for streaming responses"
            )
        
        # Execute query
        response = rag_chain.query(
            question=request.question,
            top_k=request.top_k,
            rerank_top_k=request.rerank_top_k,
            use_memory=request.use_memory
        )
        
        return QueryResponse(
            answer=response.answer,
            sources=response.sources_summary,
            timing={
                "retrieval": response.retrieval_time,
                "generation": response.generation_time,
                "total": response.total_time
            },
            session_id=request.session_id,
            cache_hit=False  # Would need to track this separately
        )
    
    except Exception as e:
        rag_logger.log_error("query_failed", str(e), {"question": request.question[:100]})
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    """
    Query the RAG system with streaming response.
    
    Returns a server-sent events (SSE) stream of tokens.
    """
    global rag_chain
    
    if rag_chain is None or not rag_chain.is_ready:
        raise HTTPException(
            status_code=400,
            detail="RAG pipeline not initialized. Call /initialize first."
        )
    
    async def generate_stream():
        """Generate SSE stream of answer tokens."""
        try:
            token_stream, docs, scores = rag_chain.query_stream(
                question=request.question,
                top_k=request.top_k,
                rerank_top_k=request.rerank_top_k,
                use_memory=request.use_memory
            )
            
            # Stream tokens
            for token in token_stream:
                yield f"data: {json.dumps({'token': token})}\n\n"
                await asyncio.sleep(0)  # Allow other tasks to run
            
            # Send sources and timing at the end
            sources = [
                {
                    "source": doc.metadata.get("source", "Unknown"),
                    "page": doc.metadata.get("page_number", "N/A"),
                    "relevance": float(score)
                }
                for doc, score in zip(docs, scores)
            ]
            
            yield f"data: {json.dumps({'sources': sources, 'done': True})}\n\n"
        
        except Exception as e:
            rag_logger.log_error("stream_failed", str(e), {"question": request.question[:100]})
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream"
    )


@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """
    Upload documents for ingestion.
    
    Documents will be processed and added to the RAG pipeline.
    """
    global rag_chain
    
    if rag_chain is None:
        raise HTTPException(
            status_code=400,
            detail="RAG pipeline not initialized. Call /initialize first."
        )
    
    try:
        # Save uploaded files temporarily
        temp_paths = []
        for file in files:
            suffix = Path(file.filename).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                content = await file.read()
                tmp.write(content)
                temp_paths.append(tmp.name)
        
        # Ingest the uploaded files
        stats = rag_chain.ingest(file_paths=temp_paths)
        
        # Clean up temp files
        for path in temp_paths:
            Path(path).unlink()
        
        return {
            "status": "success",
            "message": f"Uploaded and processed {len(files)} file(s)",
            "stats": stats
        }
    
    except Exception as e:
        rag_logger.log_error("upload_failed", str(e))
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/memory/clear")
async def clear_memory(session_id: Optional[str] = None):
    """Clear conversation memory."""
    global rag_chain
    
    if rag_chain is None:
        raise HTTPException(status_code=400, detail="RAG pipeline not initialized")
    
    rag_chain.reset_memory()
    return {"status": "success", "message": "Conversation memory cleared"}


@app.post("/cache/clear")
async def clear_cache():
    """Clear the query cache."""
    try:
        cache.clear_expired()
        return {
            "status": "success",
            "message": "Cache cleared",
            "stats": cache.stats()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cache clear failed: {str(e)}")


@app.get("/cache/stats")
async def get_cache_stats():
    """Get cache statistics."""
    stats = cache.stats()
    rag_logger.log_cache_stats(stats)
    return stats


# =============================================================
# Startup/Shutdown Events
# =============================================================
@app.on_event("startup")
async def startup_event():
    """Initialize on startup."""
    rag_logger.info("RAG API server starting...")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    rag_logger.info("RAG API server shutting down...")


# =============================================================
# Run with: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
# =============================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
