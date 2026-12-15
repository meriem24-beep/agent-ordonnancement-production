"""Entraînement du mini-LLM depuis zéro (initialisation aléatoire, aucun poids préentraîné).

    python -m atelier.llm.train [--steps 2500] [--quick]

Produit models/tokenizer.json, models/minillm.pt et models/minillm_report.json
(perte d'entraînement et de validation, perplexité, exemples, évaluation sur des
questions mises de côté).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone

import torch

from atelier import paths
from atelier.llm.corpus import build_training_text
from atelier.llm.model import GPTConfig, MiniGPT
from atelier.llm.tokenizer import BPETokenizer

SEED = 1337


def get_batch(data: torch.Tensor, block: int, batch: int, device: str):
    ix = torch.randint(0, len(data) - block - 1, (batch,))
    x = torch.stack([data[i:i + block] for i in ix])
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: MiniGPT, data: torch.Tensor, block: int, device: str, iters: int = 20) -> float:
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, block, 16, device)
        total += model(x, y)[1].item()
    model.train()
    return total / iters


def lr_at(step: int, steps: int, base: float, warmup: int = 100) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train(steps: int = 2500, batch: int = 32, block: int = 256, lr: float = 3e-3, vocab_size: int = 700,
          device: str | None = None, quiet: bool = False) -> dict:
    torch.manual_seed(SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    text, stats = build_training_text()
    held = stats.pop("heldout")
    tok = BPETokenizer.train(text, vocab_size)
    ids = torch.tensor(tok.encode(text, bos=True, eos=True), dtype=torch.long)
    cut = int(len(ids) * 0.92)
    train_data, val_data = ids[:cut], ids[cut:]
    block = min(block, len(val_data) - 2, 256)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block)
    model = MiniGPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    history, t0 = [], time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr)
        x, y = get_batch(train_data, block, batch, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            vl = estimate_loss(model, val_data, block, device)
            history.append({"step": step, "train_loss": round(loss.item(), 4), "val_loss": round(vl, 4)})
            if not quiet:
                print(f"étape {step:5d}  perte train {loss.item():.3f}  perte val {vl:.3f}", flush=True)
    paths.MODELS.mkdir(parents=True, exist_ok=True)
    tok.save(paths.MODELS / "tokenizer.json")
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict()}, paths.MODELS / "minillm.pt")
    final_val = history[-1]["val_loss"]
    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0, 1),
        "device": device, "parameters": model.n_params(), "config": cfg.to_dict(), "steps": steps, "batch": batch,
        "learning_rate": lr, "tokenizer_vocab": tok.vocab_size, "corpus": stats, "tokens_total": int(len(ids)),
        "tokens_train": int(len(train_data)), "tokens_val": int(len(val_data)), "history": history,
        "final_val_loss": final_val, "val_perplexity": round(math.exp(final_val), 2),
        "pretrained": False, "note": "Modèle pédagogique entraîné depuis zéro sur le corpus du projet.",
    }
    from atelier.llm.assistant import MiniLLM, evaluate_heldout
    llm = MiniLLM.load()
    report["heldout_eval"] = evaluate_heldout(llm, held)
    report["samples"] = [{"question": q, **llm.ask_with_context(q, [])} for q in
                         ["Qu'est-ce que le makespan ?", "Que fait la replanification ?"]]
    (paths.MODELS / "minillm_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="200 étapes (test)")
    a = ap.parse_args()
    r = train(steps=200 if a.quick else a.steps, batch=a.batch)
    print(f"Mini-LLM : {r['parameters']:,} paramètres, perte val {r['final_val_loss']}, "
          f"perplexité {r['val_perplexity']}, F1 mots (questions inédites) {r['heldout_eval']['token_f1']}")


if __name__ == "__main__":
    main()
