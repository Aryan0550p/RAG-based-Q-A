"""
Intelligent Query Caching for RAG Pipeline.
Caches embeddings, retrieval results, and LLM responses.
"""

import hashlib
import json
import pickle
from pathlib import Path
from typing import Optional, Any, Dict
from datetime import datetime, timedelta

import numpy as np
from src.config import DATA_DIR

CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

class RAGCache:
    """Smart caching for RAG pipeline components."""
    
    def __init__(self, ttl_hours: int = 24):
        self.ttl = timedelta(hours=ttl_hours)
        self.embedding_cache = CACHE_DIR / "embeddings.pkl"
        self.response_cache = CACHE_DIR / "responses.pkl" 
        self.retrieval_cache = CACHE_DIR / "retrievals.pkl"
        
    def _cache_key(self, text: str, context: str = "") -> str:
        """Generate cache key from text + context."""
        combined = f"{text}:{context}"
        return hashlib.sha256(combined.encode()).hexdigest()[:16]
    
    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        """Get cached embedding for text."""
        try:
            if self.embedding_cache.exists():
                with open(self.embedding_cache, 'rb') as f:
                    cache = pickle.load(f)
                key = self._cache_key(text)
                if key in cache:
                    entry = cache[key]
                    if datetime.now() - entry['timestamp'] < self.ttl:
                        return entry['embedding']
        except:
            pass
        return None
    
    def set_embedding(self, text: str, embedding: np.ndarray):
        """Cache embedding for text."""
        try:
            cache = {}
            if self.embedding_cache.exists():
                with open(self.embedding_cache, 'rb') as f:
                    cache = pickle.load(f)
            
            key = self._cache_key(text)
            cache[key] = {
                'embedding': embedding,
                'timestamp': datetime.now()
            }
            
            with open(self.embedding_cache, 'wb') as f:
                pickle.dump(cache, f)
        except:
            pass
    
    def get_response(self, question: str, doc_context: str) -> Optional[Dict[str, Any]]:
        """Get cached response for question + context."""
        try:
            if self.response_cache.exists():
                with open(self.response_cache, 'rb') as f:
                    cache = pickle.load(f)
                key = self._cache_key(question, doc_context)
                if key in cache:
                    entry = cache[key]
                    if datetime.now() - entry['timestamp'] < self.ttl:
                        return entry['response']
        except:
            pass
        return None
    
    def set_response(self, question: str, doc_context: str, response: Dict[str, Any]):
        """Cache response for question + context."""
        try:
            cache = {}
            if self.response_cache.exists():
                with open(self.response_cache, 'rb') as f:
                    cache = pickle.load(f)
            
            key = self._cache_key(question, doc_context)  
            cache[key] = {
                'response': response,
                'timestamp': datetime.now()
            }
            
            with open(self.response_cache, 'wb') as f:
                pickle.dump(cache, f)
        except:
            pass
    
    def clear_expired(self):
        """Remove expired entries from all caches."""
        for cache_file in [self.embedding_cache, self.response_cache, self.retrieval_cache]:
            if cache_file.exists():
                try:
                    with open(cache_file, 'rb') as f:
                        cache = pickle.load(f)
                    
                    # Remove expired entries
                    now = datetime.now()
                    cache = {k: v for k, v in cache.items() 
                            if now - v['timestamp'] < self.ttl}
                    
                    with open(cache_file, 'wb') as f:
                        pickle.dump(cache, f)
                except:
                    pass
    
    def stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        stats = {"embeddings": 0, "responses": 0, "retrievals": 0}
        
        for cache_name, cache_file in [
            ("embeddings", self.embedding_cache),
            ("responses", self.response_cache), 
            ("retrievals", self.retrieval_cache)
        ]:
            if cache_file.exists():
                try:
                    with open(cache_file, 'rb') as f:
                        cache = pickle.load(f)
                    stats[cache_name] = len(cache)
                except:
                    pass
        
        return stats

# Global cache instance
cache = RAGCache()