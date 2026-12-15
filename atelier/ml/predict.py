"""Inférence : classe, confiance, abstention et facteurs explicatifs."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from atelier import paths
from atelier.ml.train import METRICS_FILE, MODEL_FILE


class ModelUnavailable(RuntimeError):
    pass


class InvalidInput(ValueError):
    pass


class DefectModel:
    """Enveloppe du Pipeline complet (mise à l'échelle + classifieur) sauvegardé."""

    def __init__(self, bundle: dict):
        self.pipeline = bundle["pipeline"]
        self.features: list[str] = bundle["features"]
        self.classes: list[str] = bundle["classes"]
        self.threshold: float = float(bundle["threshold"])
        self.stats: dict = bundle["feature_stats"]
        self.importance: list[dict] = bundle["importance"]

    @classmethod
    def load(cls, folder: Path | None = None) -> "DefectModel":
        p = Path(folder or paths.MODELS) / MODEL_FILE
        if not p.exists():
            raise ModelUnavailable(f"{p} absent : lancez `python -m atelier.ml.train` après le téléchargement du dataset.")
        # Sécurité : joblib/pickle exécute du code au chargement. On ne charge que NOTRE fichier local.
        return cls(joblib.load(p))

    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        if not rows:
            raise InvalidInput("Aucune ligne à prédire.")
        df = pd.DataFrame(rows)
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise InvalidInput(f"Colonnes manquantes : {missing[:6]}{'…' if len(missing) > 6 else ''}")
        df = df[self.features].apply(pd.to_numeric, errors="coerce")
        if df.isna().any().any():
            bad = df.columns[df.isna().any()].tolist()
            raise InvalidInput(f"Valeurs non numériques ou absentes dans : {bad[:6]}")
        return df

    def predict_rows(self, rows: list[dict], explain: bool = True) -> list[dict]:
        df = self._frame(rows)
        proba = self.pipeline.predict_proba(df)
        classes = list(self.pipeline.named_steps["clf"].classes_)
        out = []
        for i in range(len(df)):
            p = proba[i]
            k = int(np.argmax(p))
            conf = float(p[k])
            res = {"label": classes[k], "confidence": round(conf, 4), "abstain": conf < self.threshold,
                   "probabilities": {c: round(float(v), 4) for c, v in zip(classes, p)}}
            if explain:
                res["factors"] = self._factors(df.iloc[i])
            out.append(res)
        return out

    def _factors(self, row: pd.Series, top: int = 5) -> list[dict]:
        """Variables globalement importantes, avec l'écart de cette plaque à la médiane d'apprentissage."""
        factors = []
        for item in self.importance[:top]:
            f = item["feature"]
            s = self.stats[f]
            z = (float(row[f]) - s["median"]) / (s["std"] or 1.0)
            factors.append({"feature": f, "value": float(row[f]), "median": s["median"], "z": round(z, 2),
                            "importance": round(item["importance"], 4)})
        return factors


@lru_cache(maxsize=1)
def get_model() -> DefectModel:
    return DefectModel.load()


def load_metrics(folder: Path | None = None) -> dict | None:
    p = Path(folder or paths.MODELS) / METRICS_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
