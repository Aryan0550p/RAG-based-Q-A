@echo off
REM Start the RAG Q&A REST API Server

echo Starting RAG Q&A REST API Server...
echo.
echo API will be available at: http://localhost:8000
echo API Documentation: http://localhost:8000/docs
echo.

cd /d "%~dp0"
call venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

pause
