"""Minimal import check - one at a time."""
import sys
sys.path.insert(0, ".")

print("1. Testing config...", flush=True)
from src.config import CHUNK_SIZE, CHUNK_OVERLAP
print(f"   OK (chunk_size={CHUNK_SIZE})", flush=True)

print("2. Testing ingestion...", flush=True)
from src.ingestion import ingest_documents
print("   OK", flush=True)

print("3. Testing vectorstore...", flush=True)
from src.vectorstore import EmbeddingEngine, create_vector_store
print("   OK", flush=True)

print("4. Testing retriever...", flush=True)
from src.retriever import HybridRetriever
print("   OK", flush=True)

print("5. Testing generator...", flush=True)
from src.generator import create_generator
print("   OK", flush=True)

print("6. Testing rag_chain...", flush=True)
from src.rag_chain import RAGChain
print("   OK", flush=True)

print("7. Testing evaluation...", flush=True)
from src.evaluation import run_evaluation
print("   OK", flush=True)

print("\nALL IMPORTS PASSED!", flush=True)
