@echo off
REM Clinical Scribe — NVIDIA NeMo Production Server
REM
REM STEP 1: Start NeMo-Speech.cpp in another terminal first:
REM   nemo-speech serve --asr-model nemotron-3.5 --diar-model nemotron-3-diarization --port 8090
REM
REM STEP 2: Run this script to start the web server

echo ============================================================
echo  Clinical Scribe — NVIDIA NeMo Production
echo  URL: http://127.0.0.1:8000
echo  Requires: nemo-speech serve running on port 8090
echo ============================================================

set PROJECT_ROOT=%~dp0

if not exist "%PROJECT_ROOT%venv\Scripts\uvicorn.exe" (
    echo [ERROR] venv not found. Run: python -m venv venv ^&^& venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

"%PROJECT_ROOT%venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8000 --reload
