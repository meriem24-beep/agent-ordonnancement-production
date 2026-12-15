"""Construction du corpus d'entraînement du mini-LLM.

Sources (toutes rédigées par l'équipe ou issues du dépôt, aucune donnée externe) :
* corpus/connaissances.txt : faits et paires question-réponse ;
* docs/*.md : documentation du projet ;
* la configuration d'atelier (data/plant/*.csv), verbalisée en phrases.
Le texte d'entraînement mélange des paragraphes bruts (modélisation du langage) et des
exemples au format du RAG : « Contexte / Question / Réponse », pour que le modèle
apprenne à répondre à partir du contexte fourni.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd

from atelier import paths
from atelier.llm.retrieval import Passage, Retriever

DOC_FILES = ["ARCHITECTURE.md", "DATASET_CARD.md", "MINI_LLM.md"]


def parse_knowledge(path: Path) -> tuple[list[Passage], list[tuple[str, str]]]:
    passages, pairs = [], []
    text = Path(path).read_text(encoding="utf-8")
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block or block.startswith("#"):
            continue
        lines = [ln.strip() for ln in block.splitlines()]
        if lines[0].startswith("Q:"):
            q = lines[0][2:].strip()
            a = " ".join(ln[2:].strip() for ln in lines[1:] if ln.startswith("R:"))
            if q and a:
                pairs.append((q, a))
        else:
            passages.append(Passage(" ".join(lines), "corpus/connaissances.txt"))
    return passages, pairs


def plant_passages(plant_dir: Path | None = None) -> list[Passage]:
    folder = Path(plant_dir or paths.PLANT)
    out = []
    try:
        for r in pd.read_csv(folder / "machines.csv").itertuples(index=False):
            out.append(Passage(f"La machine {r.machine_id} est un poste de type {r.machine_type} nommé {r.machine_name}, "
                               f"disponible {r.available_minutes_per_day} minutes par jour.", "data/plant/machines.csv"))
        for r in pd.read_csv(folder / "operators.csv").itertuples(index=False):
            out.append(Passage(f"L'opérateur {r.operator_id}, {r.operator_name}, est qualifié pour : "
                               f"{str(r.skills).replace(';', ', ')}. Il travaille de {r.shift_start} à {r.shift_end}.",
                               "data/plant/operators.csv"))
    except FileNotFoundError:
        pass
    return out


def doc_passages(docs_dir: Path | None = None) -> list[Passage]:
    folder = Path(docs_dir or paths.DOCS)
    out = []
    for name in DOC_FILES:
        p = folder / name
        if not p.exists():
            continue
        for block in re.split(r"\n\s*\n", p.read_text(encoding="utf-8")):
            clean = re.sub(r"[#*`|>_-]+", " ", block)
            clean = re.sub(r"\s+", " ", clean).strip()
            if 60 <= len(clean) <= 700:
                out.append(Passage(clean, f"docs/{name}"))
    return out


def load_passages(holdout: set[str] | None = None) -> tuple[list[Passage], list[tuple[str, str]]]:
    """Passages de connaissance et paires Q/R. Les questions de `holdout` sont retirées des passages."""
    k_pass, pairs = parse_knowledge(paths.CORPUS / "connaissances.txt")
    qa_passages = [Passage(f"{q} {a}", "corpus/connaissances.txt") for q, a in pairs if q not in (holdout or set())]
    return k_pass + qa_passages + doc_passages() + plant_passages(), pairs


def format_prompt(context: list[str], question: str) -> str:
    ctx = "\n".join(f"- {c}" for c in context)
    return f"Contexte :\n{ctx}\nQuestion : {question}\nRéponse :"


def split_holdout(pairs: list[tuple[str, str]], every: int = 5) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Une paire sur `every` est mise de côté pour évaluer le modèle sur des questions jamais vues."""
    train = [p for i, p in enumerate(pairs) if i % every != 0]
    held = [p for i, p in enumerate(pairs) if i % every == 0]
    return train, held


def build_training_text(seed: int = 7, holdout_every: int = 5) -> tuple[str, dict]:
    """Retourne le texte d'entraînement et des statistiques (les paires mises de côté sont exclues)."""
    rng = random.Random(seed)
    _, all_pairs = load_passages()
    train_pairs, held = split_holdout(all_pairs, holdout_every)
    passages, _ = load_passages({q for q, _ in held})
    retriever = Retriever(passages)
    samples = [p.text for p in passages]
    for q, a in train_pairs:
        hits = [p.text for p, _ in retriever.search(q, k=3, min_score=0.0)]
        for ctx in (hits[:1], hits[:2], hits[:2][::-1], hits[:3]):
            if ctx:
                samples.append(f"{format_prompt(ctx, q)} {a}")
        samples.append(f"Question : {q}\nRéponse : {a}")
    rng.shuffle(samples)
    text = "\n\n".join(samples)
    return text, {"passages": len(passages), "qa_pairs_train": len(train_pairs), "qa_pairs_heldout": len(held),
                  "samples": len(samples), "chars": len(text), "heldout": held}
