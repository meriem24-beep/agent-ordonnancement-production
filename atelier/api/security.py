"""Clé d'API (optionnelle), journal d'audit et format d'erreur unique."""
from __future__ import annotations

import json
import os
import secrets
import threading
from datetime import datetime, timezone

from fastapi import Header

from atelier import paths

_lock = threading.Lock()


class ApiError(Exception):
    """Erreur applicative : le client réagit au `code` (stable), pas au message."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _keys() -> list[str]:
    return [k.strip() for k in os.environ.get("ATELIER_API_KEYS", "").split(",") if k.strip()]


def auth_enabled() -> bool:
    return bool(_keys())


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    keys = _keys()
    if not keys:
        return
    if not x_api_key:
        raise ApiError(401, "NON_AUTHENTIFIE", "Clé d'API absente.")
    if not any(secrets.compare_digest(x_api_key, k) for k in keys):  # comparaison à temps constant
        raise ApiError(401, "NON_AUTHENTIFIE", "Clé d'API invalide.")  # la clé n'est jamais renvoyée


def audit(action: str, **details) -> None:
    """Journal JSONL des actions de l'application (jamais de clé ni de données personnelles)."""
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    line = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "action": action, **details}
    with _lock, open(paths.LOGS / "audit.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def read_audit(limit: int = 100) -> list[dict]:
    p = paths.LOGS / "audit.jsonl"
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(x) for x in reversed(lines) if x.strip()]
