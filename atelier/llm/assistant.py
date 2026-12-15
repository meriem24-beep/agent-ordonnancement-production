"""Assistant RAG : recherche documentaire + mini-LLM maison.

Le mini-LLM ne reçoit que des passages retrouvés (affichés comme sources). S'il n'y a
aucun passage pertinent, l'assistant dit qu'il ne sait pas au lieu d'inventer.
Si le modèle n'est pas entraîné, le résultat est clairement étiqueté « sans LLM ».
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from atelier import paths
from atelier.llm.corpus import format_prompt, load_passages
from atelier.llm.retrieval import Passage, Retriever
from atelier.llm.tokenizer import BPETokenizer

MAX_NEW = 110
CTX_CHARS = 380
_WORD = re.compile(r"[a-zàâçéèêëîïôûùüÿœ0-9]{4,}", re.IGNORECASE)


class LLMUnavailable(RuntimeError):
    pass


class MiniLLM:
    def __init__(self, model, tok: BPETokenizer, report: dict | None):
        self.model, self.tok, self.report = model, tok, report or {}

    @classmethod
    def load(cls, folder: Path | None = None) -> "MiniLLM":
        import torch
        from atelier.llm.model import GPTConfig, MiniGPT
        folder = Path(folder or paths.MODELS)
        ckpt, tokp = folder / "minillm.pt", folder / "tokenizer.json"
        if not ckpt.exists() or not tokp.exists():
            raise LLMUnavailable("Mini-LLM non entraîné : lancez `python -m atelier.llm.train`.")
        data = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = MiniGPT(GPTConfig(**data["config"]))
        model.load_state_dict(data["state_dict"])
        model.eval()
        rp = folder / "minillm_report.json"
        return cls(model, BPETokenizer.load(tokp), json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None)

    def info(self) -> dict:
        return {"parameters": self.model.n_params(), "config": self.model.cfg.to_dict(),
                "val_perplexity": self.report.get("val_perplexity"), "steps": self.report.get("steps"),
                "pretrained": False}

    def _fit_prompt(self, question: str, contexts: list[str]) -> list[int]:
        budget = self.model.cfg.block_size - MAX_NEW
        ctx = [c[:CTX_CHARS] for c in contexts]
        while True:
            ids = self.tok.encode(format_prompt(ctx, question), bos=True)
            if len(ids) <= budget or not ctx:
                return ids[-budget:]
            ctx = ctx[:-1] if len(ctx) > 1 else [ctx[0][: max(60, len(ctx[0]) // 2)]]

    def ask_with_context(self, question: str, contexts: list[str]) -> dict:
        import torch
        ids = self._fit_prompt(question, contexts)
        out = self.model.generate(torch.tensor([ids]), MAX_NEW, temperature=0.0, stop_id=self.tok.eos_id)
        new = out[0].tolist()[len(ids):]
        if new and new[-1] == self.tok.eos_id:
            new = new[:-1]
        text = self.tok.decode(new).strip()
        text = re.split(r"\n\s*(?:Question|Contexte)\s*:", text)[0].strip()
        return {"answer": text, "prompt_tokens": len(ids), "generated_tokens": len(new)}


def grounding(answer: str, contexts: list[str]) -> float:
    words = {w.lower() for w in _WORD.findall(answer)}
    if not words:
        return 0.0
    ctx = " ".join(contexts).lower()
    return round(sum(1 for w in words if w in ctx) / len(words), 2)


def token_f1(pred: str, ref: str) -> float:
    a, b = [w.lower() for w in _WORD.findall(pred)], [w.lower() for w in _WORD.findall(ref)]
    if not a or not b:
        return 0.0
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    if common == 0:
        return 0.0
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def evaluate_heldout(llm: MiniLLM, held: list[tuple[str, str]]) -> dict:
    """Évalue sur des questions NON vues à l'entraînement, avec contexte retrouvé (sans la paire elle-même)."""
    passages, _ = load_passages({q for q, _ in held})
    retr = Retriever(passages)
    rows = []
    for q, ref in held:
        ctx = [p.text for p, _ in retr.search(q, k=2)]
        res = llm.ask_with_context(q, ctx)
        rows.append({"question": q, "reference": ref, "answer": res["answer"], "token_f1": round(token_f1(res["answer"], ref), 3),
                     "grounding": grounding(res["answer"], ctx), "context_found": bool(ctx)})
    n = max(1, len(rows))
    return {"n": len(rows), "token_f1": round(sum(r["token_f1"] for r in rows) / n, 3),
            "grounding": round(sum(r["grounding"] for r in rows) / n, 3), "cases": rows}


class Assistant:
    def __init__(self, llm: MiniLLM | None = None, error: str | None = None):
        self.llm, self.error = llm, error
        passages, _ = load_passages()
        self.static = passages

    @classmethod
    def create(cls) -> "Assistant":
        try:
            return cls(MiniLLM.load())
        except Exception as exc:  # noqa: BLE001
            return cls(None, str(exc))

    def status(self) -> dict:
        return {"llm_ready": self.llm is not None, "error": self.error, "model": self.llm.info() if self.llm else None}

    def answer(self, question: str, live: list[Passage] | None = None) -> dict:
        retr = Retriever(self.static + list(live or []))
        hits = retr.search(question, k=2)
        sources = [{"source": p.source, "text": p.text, "score": round(s, 3)} for p, s in hits]
        if not hits:
            return {"answer": "Je ne sais pas : aucun passage des documents du projet ne répond à cette question.",
                    "sources": [], "generated_by": "aucun (pas de source pertinente)", "grounding": None}
        contexts = [p.text for p, _ in hits]
        if self.llm is None:
            best = hits[0][0].text
            return {"answer": best, "sources": sources, "generated_by": "recherche documentaire seule (mini-LLM non entraîné)",
                    "grounding": 1.0, "warning": self.error}
        res = self.llm.ask_with_context(question, contexts)
        g = grounding(res["answer"], contexts)
        out = {"answer": res["answer"] or "Je ne sais pas.", "sources": sources, "grounding": g,
               "generated_by": f"mini-LLM maison ({self.llm.model.n_params():,} paramètres)"}
        if g < 0.4:
            out["warning"] = "Réponse peu appuyée par les sources : à vérifier dans les passages cités."
        return out
