"""Prépare tout au premier démarrage : dataset réel, classifieur, mini-LLM. Idempotent."""
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atelier import paths  # noqa: E402
from atelier.ml import dataset  # noqa: E402


def step(name: str, fn) -> bool:
    print(f"\n=== {name} ===", flush=True)
    try:
        fn()
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"ÉCHEC « {name} » : {exc}", flush=True)
        if os.environ.get("BOOTSTRAP_DEBUG"):
            traceback.print_exc()
        return False


def get_data() -> None:
    dataset.download()
    print(f"Dataset réel prêt : {dataset.raw_path()}")


def train_ml() -> None:
    from atelier.ml.train import MODEL_FILE, main
    if (paths.MODELS / MODEL_FILE).exists():
        print("Classifieur déjà entraîné.")
        return
    main()


def train_llm() -> None:
    if (paths.MODELS / "minillm.pt").exists():
        print("Mini-LLM déjà entraîné.")
        return
    from atelier.llm.train import train
    r = train(steps=int(os.environ.get("LLM_STEPS", "2500")))
    print(f"Mini-LLM : {r['parameters']:,} paramètres, perplexité {r['val_perplexity']}")


if __name__ == "__main__":
    ok = step("Dataset réel (Kaggle / UCI)", get_data)
    if ok:
        step("Classifieur de défauts", train_ml)
    step("Mini-LLM", train_llm)
    if not ok:
        print("\nAttention : sans dataset réel, l'application démarre mais affiche l'étape de préparation requise.")
