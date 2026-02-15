@echo off
REM Start the RAG Q&A Streamlit App

echo Starting RAG Q&A Streamlit App...
echo.
echo App will be available at: http://localhost:8501
echo.

cd /d "%~dp0"
call venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.port 8501

pause
