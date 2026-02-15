"""
Example usage of the RAG Q&A API.
Demonstrates all API endpoints with sample requests.
"""

import requests
import json
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000"


def test_health():
    """Check API health."""
    print("\n=== Health Check ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def initialize_rag(llm_provider="ollama"):
    """Initialize the RAG pipeline."""
    print("\n=== Initialize RAG Pipeline ===")
    response = requests.post(
        f"{BASE_URL}/initialize",
        json={
            "llm_provider": llm_provider,
            "use_reranker": True,
            "use_hybrid": True,
            "enable_cache": True
        }
    )
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def query_documents(question: str, streaming: bool = False):
    """Query the RAG system."""
    print(f"\n=== Query: {question} ===")
    
    if streaming:
        # Streaming query
        response = requests.post(
            f"{BASE_URL}/query/stream",
            json={
                "question": question,
                "top_k": 8,
                "rerank_top_k": 4,
                "use_memory": True
            },
            stream=True
        )
        
        print("Streaming response:")
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith('data: '):
                    data = json.loads(line[6:])
                    if 'token' in data:
                        print(data['token'], end='', flush=True)
                    elif 'sources' in data:
                        print(f"\n\nSources: {len(data['sources'])} documents")
                    elif 'error' in data:
                        print(f"\nError: {data['error']}")
        print()
    else:
        # Regular query
        response = requests.post(
            f"{BASE_URL}/query",
            json={
                "question": question,
                "top_k": 8,
                "rerank_top_k": 4,
                "use_memory": True
            }
        )
        print(f"Status: {response.status_code}")
        result = response.json()
        print(f"\nAnswer: {result['answer']}")
        print(f"\nSources: {len(result['sources'])}")
        print(f"\nTiming:")
        print(f"  Retrieval: {result['timing']['retrieval']}s")
        print(f"  Generation: {result['timing']['generation']}s")
        print(f"  Total: {result['timing']['total']}s")
        return result


def upload_files(file_paths: list):
    """Upload documents to the RAG system."""
    print(f"\n=== Upload {len(file_paths)} documents ===")
    
    files = []
    for file_path in file_paths:
        if Path(file_path).exists():
            files.append(
                ('files', (Path(file_path).name, open(file_path, 'rb')))
            )
    
    response = requests.post(
        f"{BASE_URL}/upload",
        files=files
    )
    
    # Close file handles
    for _, (_, fh) in files:
        fh.close()
    
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def get_cache_stats():
    """Get cache statistics."""
    print("\n=== Cache Statistics ===")
    response = requests.get(f"{BASE_URL}/cache/stats")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def clear_cache():
    """Clear the query cache."""
    print("\n=== Clear Cache ===")
    response = requests.post(f"{BASE_URL}/cache/clear")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def clear_memory():
    """Clear conversation memory."""
    print("\n=== Clear Memory ===")
    response = requests.post(f"{BASE_URL}/memory/clear")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    return response.json()


def main():
    """Run example workflow."""
    print("=" * 60)
    print("RAG Q&A API - Example Usage")
    print("=" * 60)
    
    # 1. Check health
    health = test_health()
    
    # 2. Initialize if needed
    if not health.get('initialized'):
        print("\nInitializing RAG pipeline...")
        initialize_rag()
    
    # 3. Query (with cache test)
    question = "What are the main topics covered in the documents?"
    
    # First query (no cache)
    print("\n--- First query (no cache) ---")
    result1 = query_documents(question)
    
    # Second query (should hit cache)
    print("\n--- Second query (should hit cache) ---")
    result2 = query_documents(question)
    
    # 4. Try streaming
    print("\n--- Streaming query ---")
    query_documents("Can you summarize the key points?", streaming=True)
    
    # 5. Check cache stats
    get_cache_stats()
    
    # 6. Clear memory for new conversation
    clear_memory()
    
    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Run specific function
        func_name = sys.argv[1]
        if func_name == "query" and len(sys.argv) > 2:
            query_documents(sys.argv[2])
        elif func_name == "init":
            initialize_rag()
        elif func_name == "health":
            test_health()
        elif func_name == "cache":
            get_cache_stats()
        else:
            print(f"Unknown command: {func_name}")
            print("Usage: python api_example.py [query|init|health|cache]")
    else:
        # Run full example
        main()
