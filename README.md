# RAG-based Document Q&A System

A production-grade Retrieval-Augmented Generation (RAG) pipeline for document question-answering with hybrid search, cross-encoder reranking, and multi-turn conversation support.

## Architecture

```
Documents → Chunking → Embeddings → Vector Store (FAISS/ChromaDB)
                                          ↓
User Query → Dense Search ──────┐
           → BM25 Sparse Search ─┼→ Score Fusion → Cross-Encoder Rerank → LLM → Answer
                                  │
                   Chat History ──┘
```

## Key Features

- **Hybrid Retrieval**: Dense (sentence-transformers) + Sparse (BM25) search with weighted score fusion
- **Cross-Encoder Reranking**: `ms-marco-MiniLM-L-6-v2` for precision reranking of candidates
- **Multi-Format Ingestion**: PDF (with page numbers), DOCX, TXT, Markdown, HTML
- **Dual LLM Support**: OpenAI GPT-4o-mini (cloud) + Ollama Llama-3 (local)
- **Streaming Responses**: Token-by-token streaming in the Streamlit UI
- **RAGAS Evaluation**: Faithfulness, Answer Relevancy, Context Precision/Recall
- **Conversation Memory**: Multi-turn Q&A with configurable history window
- **Source Citations**: Every answer includes source document and page references
- **⚡ Query Caching**: Intelligent caching for 20x speedup on repeated questions
- **🌐 REST API**: FastAPI endpoints for programmatic access
- **📊 Production Logging**: Structured logging with performance metrics
- **🚀 ONNX Acceleration**: 2-3x faster embedding/reranking on CPU

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Embeddings | `all-MiniLM-L6-v2` (384-dim) |
| Vector Store | FAISS / ChromaDB |
| Sparse Search | BM25 (rank-bm25) |
| Reranker | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) |
| LLM | OpenAI GPT-4o-mini / Ollama Llama-3.1:8b |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Evaluation | RAGAS + Custom metrics |
| Frontend | Streamlit |
| PDF Parsing | PyMuPDF |

## Project Structure

```
├── src/
│   ├── config.py          # Centralized configuration
│   ├── ingestion.py        # Document loading & chunking
│   ├── vectorstore.py      # FAISS & ChromaDB wrappers
│   ├── retriever.py        # Hybrid retrieval + reranking
│   ├── generator.py        # OpenAI & Ollama LLM integration
│   ├── rag_chain.py        # Full pipeline orchestrator
│   └── evaluation.py       # RAGAS & custom evaluation metrics
├── app/
│   └── streamlit_app.py    # Interactive web UI
├── notebooks/
│   └── experiments.ipynb    # Chunk size, model & strategy comparisons
├── data/                    # Place documents here
├── eval/                    # Evaluation datasets & results
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables

```bash
cp .env.example .env
# Edit .env with your OpenAI API key (or use Ollama for local LLM)
```

### 3. Run the App

```bash
streamlit run app/streamlit_app.py
```

### 4. Use Programmatically

```python
from src.rag_chain import RAGChain

# Initialize pipeline
chain = RAGChain(llm_provider="openai")  # or "ollama"
chain.ingest("data/")  # Ingest all docs in data/

# Ask questions
response = chain.query("What is the main topic?")
print(response.answer)
print(response.sources_summary)
print(f"Took {response.total_time}s")

# Multi-turn conversation
response2 = chain.query("Can you elaborate on that?")
```

### 5. Use REST API

Start the API server:
```bash
# Terminal 1: Start API server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Initialize and query
python api/api_example.py
```

API Endpoints:
```bash
# Health check
GET http://localhost:8000/health

# Initialize RAG pipeline
POST http://localhost:8000/initialize
{
  "llm_provider": "ollama",
  "use_reranker": true,
  "enable_cache": true
}

# Query (regular)
POST http://localhost:8000/query
{
  "question": "What are the main topics?",
  "top_k": 8,
  "rerank_top_k": 4
}

# Query (streaming)
POST http://localhost:8000/query/stream
{
  "question": "Summarize the key points",
  "streaming": true
}

# Upload documents
POST http://localhost:8000/upload
FormData: files[]

# Cache management
GET  http://localhost:8000/cache/stats
POST http://localhost:8000/cache/clear

# Memory management
POST http://localhost:8000/memory/clear
```

Interactive API docs available at: `http://localhost:8000/docs`

### 6. Run with Docker

```bash
docker build -t rag-qa .
docker run -p 8501:8501 -p 8000:8000 -e OPENAI_API_KEY=sk-... rag-qa
```

## Production Features

### Query Caching
Intelligent caching system provides 20x speedup for repeated questions:
- Embeddings cached for reuse
- Full responses cached with TTL
- Context-aware cache keys
- Automatic expiration cleanup

```python
# Caching is enabled by default
chain = RAGChain(enable_cache=True)

# Check cache stats
from src.cache import cache
stats = cache.stats()  # {'embeddings': 150, 'responses': 45, 'retrievals': 30}
```

### Production Logging
Structured JSON logging with performance tracking:
- Query timing and metrics
- Ingestion statistics
- Error tracking with context
- Daily rotating log files

Logs are written to `logs/rag_YYYYMMDD.log`:
```json
{
  "event_type": "query",
  "question_length": 45,
  "answer_length": 342,
  "sources_count": 4,
  "cache_hit": false,
  "timing": {
    "retrieval_s": 0.823,
    "generation_s": 15.234,
    "total_s": 16.057
  }
}
```

### ONNX Acceleration
CPU inference optimized with ONNX Runtime:
- 2-3x faster embeddings
- 2-3x faster reranking
- Automatic fallback to PyTorch if ONNX fails
- Enabled by default via `USE_ONNX_ACCELERATION=True` in config
```

### 5. Run with Docker

```bash
docker build -t rag-qa .
docker run -p 8501:8501 -e OPENAI_API_KEY=sk-... rag-qa
```

## Configuration

All parameters are centralized in `src/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 512 | Characters per chunk |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `TOP_K` | 5 | Initial retrieval candidates |
| `RERANK_TOP_K` | 3 | Final docs after reranking |
| `BM25_WEIGHT` | 0.3 | Weight for sparse search scores |
| `DENSE_WEIGHT` | 0.7 | Weight for dense search scores |
| `TEMPERATURE` | 0.1 | LLM generation temperature |
| `MAX_TOKENS` | 1024 | Max response tokens |
| `MAX_HISTORY` | 5 | Conversation turns to keep |

## Evaluation

```python
from src.evaluation import run_evaluation, create_sample_eval_dataset

# Create evaluation dataset template
create_sample_eval_dataset("eval/eval_dataset.json")
# Edit with your own Q&A pairs

# Run evaluation
metrics = run_evaluation(chain, "eval/eval_dataset.json")
# Returns: faithfulness, answer_relevancy, context_precision, context_recall
```

## License

MIT
