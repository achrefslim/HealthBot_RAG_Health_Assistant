@echo off
REM setup.bat - one-time setup for HealthBot. Double-click it or run it from this folder.
cd /d "%~dp0"

echo === 1/4 Pulling the embedding model ===
ollama pull nomic-embed-text

echo === 2/4 Creating Python virtual environment ===
python -m venv venv
call venv\Scripts\activate

echo === 3/4 Installing Python packages ===
pip install -r requirements.txt

echo === 4/4 Downloading MedQuAD dataset ===
if not exist data mkdir data
if not exist data\MedQuAD git clone https://github.com/abachaa/MedQuAD.git data\MedQuAD

echo.
echo Setup finished. Next step:  python ingest.py
pause
