@echo off
REM Double-click to start HealthBot (Ollama must be running).
cd /d "%~dp0"
call venv\Scripts\activate
streamlit run app.py
pause
