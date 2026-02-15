"""
Production Logging for RAG Pipeline.
Structured logging with performance metrics and query tracking.
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from src.config import PROJECT_ROOT

# Create logs directory
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)


class RAGLogger:
    """Structured logger for RAG pipeline operations."""
    
    def __init__(self, name: str = "RAG"):
        self.logger = logging.getLogger(name)
        
        if not self.logger.handlers:
            self.logger.setLevel(logging.INFO)
            
            # File handler - detailed logs
            file_handler = logging.FileHandler(
                LOGS_DIR / f"rag_{datetime.now().strftime('%Y%m%d')}.log"
            )
            file_handler.setLevel(logging.INFO)
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(file_formatter)
            
            # Console handler - important messages only
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.WARNING)
            console_formatter = logging.Formatter(
                '%(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_formatter)
            
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
    
    def log_query(
        self,
        question: str,
        answer_length: int,
        retrieval_time: float,
        generation_time: float,
        total_time: float,
        sources_count: int,
        cache_hit: bool = False,
        user_id: str = "anonymous",
        error: Optional[str] = None
    ):
        """Log a query event with full metrics."""
        event = {
            "event_type": "query",
            "timestamp": datetime.now().isoformat(),
            "user_id": user_id,
            "question_length": len(question),
            "answer_length": answer_length,
            "sources_count": sources_count,
            "cache_hit": cache_hit,
            "timing": {
                "retrieval_s": round(retrieval_time, 3),
                "generation_s": round(generation_time, 3),
                "total_s": round(total_time, 3)
            },
            "error": error
        }
        
        if error:
            self.logger.error(f"Query failed: {json.dumps(event, indent=2)}")
        else:
            self.logger.info(json.dumps(event))
    
    def log_ingestion(
        self,
        file_count: int,
        chunk_count: int,
        ingestion_time: float,
        vector_store: str,
        success: bool = True,
        error: Optional[str] = None
    ):
        """Log a document ingestion event."""
        event = {
            "event_type": "ingestion",
            "timestamp": datetime.now().isoformat(),
            "file_count": file_count,
            "chunk_count": chunk_count,
            "vector_store": vector_store,
            "ingestion_time_s": round(ingestion_time, 3),
            "success": success,
            "error": error
        }
        
        if error:
            self.logger.error(f"Ingestion failed: {json.dumps(event, indent=2)}")
        else:
            self.logger.info(json.dumps(event))
    
    def log_cache_stats(self, stats: Dict[str, Any]):
        """Log cache statistics."""
        event = {
            "event_type": "cache_stats",
            "timestamp": datetime.now().isoformat(),
            "stats": stats
        }
        self.logger.info(json.dumps(event))
    
    def log_error(self, error_type: str, message: str, context: Optional[Dict] = None):
        """Log an error with context."""
        event = {
            "event_type": "error",
            "timestamp": datetime.now().isoformat(),
            "error_type": error_type,
            "message": message,
            "context": context or {}
        }
        self.logger.error(json.dumps(event, indent=2))
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)


# Global logger instance
rag_logger = RAGLogger()
