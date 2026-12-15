"""Aides de test.

ATTENTION : `fake_plates` fabrique un petit tableau fictif UNIQUEMENT pour tester
le code (formes, colonnes, validateur) hors ligne. Il n'est jamais enregistré dans
data/, jamais utilisé pour entraîner le modèle livré, et n'est pas un jeu de
données du projet. Les données du projet viennent exclusivement de Kaggle / UCI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from atelier.ml.dataset import FAULTS, FEATURES


def fake_plates(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    df = pd.DataFrame(rng.rand(n, len(FEATURES)) * 100, columns=FEATURES)
    df["Steel_Plate_Thickness"] = rng.choice([40, 80, 120, 200, 300], n)
    df["TypeOfSteel_A300"] = rng.randint(0, 2, n)
    df["TypeOfSteel_A400"] = 1 - df["TypeOfSteel_A300"]
    df["Pixels_Areas"] = rng.randint(2, 5000, n)
    labels = rng.choice(FAULTS, n)
    for f in FAULTS:
        df[f] = (labels == f).astype(int)
    return df
