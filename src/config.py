"""
Centralized configuration for the RAG Q&A System.
All tuneable parameters in one place.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db")))
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
EVAL_DIR = DATA_DIR / "evaluation"

for d in [DATA_DIR, DOCUMENTS_DIR, CHROMA_PERSIST_DIR, FAISS_INDEX_DIR, EVAL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# DOCUMENT PROCESSING
# ============================================================
SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md", ".html"]

CHUNK_SIZE = 512           # tokens per chunk
CHUNK_OVERLAP = 128        # ~25% overlap to avoid splitting items across chunks
SEPARATOR = "\n\n"         # primary split separator

# ============================================================
# EMBEDDING
# ============================================================
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = 384  # for all-MiniLM-L6-v2

# ============================================================
# PERFORMANCE
# ============================================================
USE_ONNX_ACCELERATION = True       # Use ONNX Runtime for faster CPU inference

# ============================================================
# RETRIEVAL
# ============================================================
TOP_K = 8                          # chunks to retrieve (reduced from 10)
RERANK_TOP_K = 4                   # chunks after reranking (reduced from 6)
BM25_WEIGHT = 0.3                  # hybrid search: BM25 weight
DENSE_WEIGHT = 0.7                 # hybrid search: dense weight
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
VECTOR_STORE_TYPE = "faiss"            # "faiss" or "chroma"

# ============================================================
# GENERATION
# ============================================================
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-4o-mini"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = "llama3.2:1b"

TEMPERATURE = 0.1          # low for factual Q&A
MAX_TOKENS = 1024
STREAMING = True

# ============================================================
# CONVERSATION
# ============================================================
MAX_HISTORY = 5            # keep last N exchanges in memory

# ============================================================
# EVALUATION
# ============================================================
EVAL_SAMPLE_SIZE = 50      # number of Q&A pairs for evaluation
