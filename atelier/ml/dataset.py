"""Dataset RÉEL : « Steel Plates Faults » (Semeion / UCI, miroir Kaggle).

Aucune donnée n'est générée ou simulée ici : le fichier est téléchargé depuis la
source publique ou fourni par l'utilisateur. Voir docs/DATASET_CARD.md.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from atelier import paths

META = {
    "name": "Steel Plates Faults (Faulty Steel Plates)",
    "kaggle_url": "https://www.kaggle.com/datasets/uciml/faulty-steel-plates",
    "uci_url": "https://archive.ics.uci.edu/dataset/198/steel+plates+faults",
    "uci_zip_url": "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip",
    "doi": "https://doi.org/10.24432/C5J88N",
    "authors": "M. Buscema, S. Terzi, W. Tastle (Semeion, Research Center of Sciences of Communication, Rome)",
    "donated": "2010-10-25",
    "license": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
    "rows": 1941, "features": 27, "targets": 7,
    "task": "Classification multiclasse du type de défaut d'une plaque d'acier",
    "citation": "Buscema, M., Terzi, S., & Tastle, W. (2010). Steel Plates Faults [Dataset]. "
                "UCI Machine Learning Repository. https://doi.org/10.24432/C5J88N",
}

FEATURES = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
    "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity", "Length_of_Conveyer",
    "TypeOfSteel_A300", "TypeOfSteel_A400", "Steel_Plate_Thickness", "Edges_Index", "Empty_Index",
    "Square_Index", "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index",
    "LogOfAreas", "Log_X_Index", "Log_Y_Index", "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas",
]
FAULTS = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
CSV_NAME = "faults.csv"


class DatasetUnavailable(RuntimeError):
    pass


def raw_path() -> Path:
    return paths.DATA_RAW / CSV_NAME


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def _from_uci_zip(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        nna = next(n for n in z.namelist() if n.lower().endswith("faults.nna"))
        df = pd.read_csv(z.open(nna), sep=r"\s+", header=None)
    if df.shape[1] != len(FEATURES) + len(FAULTS):
        raise DatasetUnavailable(f"Fichier UCI inattendu : {df.shape[1]} colonnes au lieu de 34.")
    df.columns = FEATURES + FAULTS
    return df


def download(force: bool = False) -> Path:
    """Télécharge le dataset réel (Kaggle via kagglehub si disponible, sinon UCI)."""
    target = raw_path()
    if target.exists() and not force:
        return target
    paths.DATA_RAW.mkdir(parents=True, exist_ok=True)
    errors, source = [], None
    try:  # 1) Kaggle (miroir officiel uciml/faulty-steel-plates)
        import kagglehub  # type: ignore
        folder = Path(kagglehub.dataset_download("uciml/faulty-steel-plates"))
        csv = next(folder.rglob("*.csv"))
        shutil.copy(csv, target)
        source = META["kaggle_url"]
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Kaggle : {exc}")
    if source is None:  # 2) UCI, source d'origine
        try:
            with urllib.request.urlopen(META["uci_zip_url"], timeout=60) as r:  # noqa: S310
                df = _from_uci_zip(r.read())
            df.to_csv(target, index=False)
            source = META["uci_zip_url"]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"UCI : {exc}")
    if source is None:
        raise DatasetUnavailable(
            "Impossible de télécharger le dataset réel.\n- " + "\n- ".join(errors) +
            f"\nSolution manuelle : télécharger faults.csv depuis {META['kaggle_url']} "
            f"et le placer dans {target}.")
    info = {"source_url": source, "kaggle_url": META["kaggle_url"], "uci_url": META["uci_url"], "doi": META["doi"],
            "license": META["license"], "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "sha256": _sha256(target), "file": str(target.name)}
    (paths.DATA_RAW / "SOURCE.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def load_faults(path: Path | None = None) -> pd.DataFrame:
    """Charge le fichier réel et ajoute la colonne cible `fault` (type de défaut)."""
    p = Path(path or raw_path())
    if not p.exists():
        raise DatasetUnavailable(
            f"{p} introuvable. Lancez `python scripts/download_data.py` (source : {META['kaggle_url']}).")
    df = pd.read_csv(p)
    if "X_Minimum" not in df.columns and df.shape[1] == len(FEATURES) + len(FAULTS):
        df.columns = FEATURES + FAULTS
    missing = [c for c in FEATURES + FAULTS if c not in df.columns]
    if missing:
        raise DatasetUnavailable(f"Colonnes absentes du fichier : {missing}")
    df = df[FEATURES + FAULTS].copy()
    flags = df[FAULTS].astype(int)
    valid = flags.sum(axis=1) == 1
    df = df[valid].reset_index(drop=True)
    df["fault"] = flags[valid].reset_index(drop=True).idxmax(axis=1)
    df.attrs["dropped_rows"] = int((~valid).sum())
    return df


def quality_report(df: pd.DataFrame) -> dict:
    """Contrôles qualité sur les données RÉELLES (aucune modification des valeurs)."""
    feats = df[FEATURES]
    return {
        "rows": int(len(df)), "columns": int(len(FEATURES)), "missing_values": int(feats.isna().sum().sum()),
        "duplicate_rows": int(feats.duplicated().sum()),
        "constant_features": [c for c in FEATURES if feats[c].nunique() <= 1],
        "dropped_rows_multiple_or_no_label": int(df.attrs.get("dropped_rows", 0)),
        "class_distribution": {k: int(v) for k, v in df["fault"].value_counts().items()},
        "imbalance_ratio": round(float(df["fault"].value_counts().max() / df["fault"].value_counts().min()), 2),
    }


def source_info() -> dict:
    p = paths.DATA_RAW / "SOURCE.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
