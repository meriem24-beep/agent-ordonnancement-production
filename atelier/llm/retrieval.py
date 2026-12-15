"""Recherche documentaire TF-IDF (RAG léger) sur les passages du projet."""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


FR_STOP = ["le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou", "est", "ce", "qu", "que", "qui",
           "quoi", "quel", "quelle", "quels", "quelles", "en", "au", "aux", "dans", "par", "pour", "sur", "a", "il",
           "elle", "se", "sont", "son", "sa", "ses", "comment", "pourquoi", "quand", "ou", "que", "ne", "pas", "on",
           "cette", "ces", "s", "n", "c", "y", "avec", "sans", "plus", "etre", "fait", "faire"]


@dataclass
class Passage:
    text: str
    source: str


class Retriever:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self.vec = TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2), sublinear_tf=True,
                                   stop_words=FR_STOP)
        self.matrix = self.vec.fit_transform([p.text for p in passages]) if passages else None

    def search(self, query: str, k: int = 2, min_score: float = 0.10) -> list[tuple[Passage, float]]:
        if not self.passages or not query.strip():
            return []
        scores = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [(self.passages[i], float(scores[i])) for i in order if scores[i] >= min_score]
