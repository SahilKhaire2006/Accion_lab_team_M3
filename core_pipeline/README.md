# Core Pipeline — Whisper + Pyannote + Groq
# Transcript generation and speaker diarization pipeline

## Architecture
- app/main.py — FastAPI application entry point
- app/api/live_routes.py — Live recording and real-time transcription endpoints
- app/services/pipeline.py — Async streaming pipeline (Whisper + Pyannote workers)
- app/services/alignment.py — MERGE LOGIC: Whisper-Pyannote temporal alignment
- app/services/diarization.py — Pyannote speaker diarization (GPU)
- app/services/utterance_manager.py — Canonical utterance tracking
- app/services/llm_correction.py — Groq LLM role correction (Doctor/Patient)
- app/transcription/whisper_service.py — Faster-Whisper ASR integration
- static/index.html — Clinical Scribe UI

## Core Merge Logic (alignment.py)
1. calculate_overlap() — temporal overlap formula between segments
2. split_segment_by_speaker_transition() — word-level long segment splitting
3. align_whisper_with_diarization() — main merge function
4. detect_interruption_overlaps() — interruption and overlap detection

## To run
  python -m venv env
  env\Scripts\pip install -r requirements.txt
  env\Scripts\uvicorn app.main:app --port 8001
