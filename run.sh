#!/usr/bin/env sh
# Lancement sans Docker (Linux / macOS).
set -e
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-llm.txt --index-url https://download.pytorch.org/whl/cpu
pip install kagglehub
python scripts/bootstrap.py
if command -v npm >/dev/null 2>&1; then (cd frontend && npm install && npm run build); fi
exec uvicorn atelier.api.app:app --host 127.0.0.1 --port 8000
