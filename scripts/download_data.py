"""Télécharge le dataset RÉEL (Kaggle uciml/faulty-steel-plates, sinon UCI) et contrôle sa qualité."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atelier.ml.dataset import DatasetUnavailable, download, load_faults, quality_report  # noqa: E402

if __name__ == "__main__":
    try:
        p = download(force="--force" in sys.argv)
        df = load_faults(p)
    except DatasetUnavailable as exc:
        print(f"ERREUR : {exc}")
        raise SystemExit(1)
    print(f"Dataset prêt : {p}")
    print(json.dumps(quality_report(df), indent=2, ensure_ascii=False))
