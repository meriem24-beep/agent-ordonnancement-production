# Lancement sans Docker (Windows PowerShell) : python 3.11 recommandé.
$ErrorActionPreference = "Stop"
if (-not (Test-Path .venv)) { python -m venv .venv }
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-llm.txt --index-url https://download.pytorch.org/whl/cpu
pip install kagglehub
python scripts/bootstrap.py
if (Get-Command npm -ErrorAction SilentlyContinue) { Push-Location frontend; npm install; npm run build; Pop-Location }
uvicorn atelier.api.app:app --host 127.0.0.1 --port 8000
