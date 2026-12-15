"""Chemins du dépôt (surchargeables avec la variable d'environnement ATELIER_HOME)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("ATELIER_HOME", Path(__file__).resolve().parents[1])).resolve()
DATA_RAW = ROOT / "data" / "raw"
PLANT = ROOT / "data" / "plant"
SCENARIO = ROOT / "data" / "scenario"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"
DOCS = ROOT / "docs"
CORPUS = ROOT / "corpus"
