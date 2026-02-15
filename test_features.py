"""
Quick test script to verify cache and logger functionality.
"""

print("Starting feature tests...")

print("\n" + "="*50)
print("TEST 1: Cache Module")
print("="*50)
try:
    from src.cache import cache
    print("✓ Cache module imported successfully")
    
    # Test cache operations
    cache.set_embedding("test_query", [0.1, 0.2, 0.3])
    result = cache.get_embedding("test_query")
    print(f"✓ Cache set/get working: {result is not None}")
    
    stats = cache.stats()
    print(f"✓ Cache stats: {stats}")
    
except Exception as e:
    print(f"✗ Cache test failed: {e}")

print("\n" + "="*50)
print("TEST 2: Logger Module")
print("="*50)
try:
    from src.logger import rag_logger
    print("✓ Logger module imported successfully")
    
    # Test logging
    rag_logger.info("Test log message")
    print("✓ Logger working")
    
    rag_logger.log_query(
        question="What is RAG?",
        answer_length=50,
        retrieval_time=1.0,
        generation_time=2.0,
        total_time=3.0,
        sources_count=2,
        cache_hit=False,
        user_id="test_user"
    )
    print("✓ Query logging working")
    
except Exception as e:
    print(f"✗ Logger test failed: {e}")

print("\n" + "="*50)
print("TEST 3: FastAPI Module")
print("="*50)
try:
    import fastapi
    import uvicorn
    print(f"✓ FastAPI {fastapi.__version__} installed")
    print(f"✓ Uvicorn {uvicorn.__version__} installed")
except Exception as e:
    print(f"✗ FastAPI test failed: {e}")

print("\n" + "="*50)
print("TEST 4: ONNX Runtime")
print("="*50)
try:
    import onnxruntime
    print(f"✓ ONNX Runtime {onnxruntime.__version__} installed")
    print(f"✓ Available providers: {onnxruntime.get_available_providers()}")
except Exception as e:
    print(f"✗ ONNX test failed: {e}")

print("\n" + "="*50)
print("All tests completed!")
print("="*50)
