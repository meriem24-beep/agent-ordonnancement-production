"""Tokenizer BPE (byte-pair encoding) écrit par l'équipe, sans bibliothèque externe.

Base : les 256 octets UTF-8 (aucun texte n'est jamais « inconnu »), puis des fusions
apprises sur le corpus. Jetons spéciaux : <pad>, <bos>, <eos>.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

_SPLIT = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+", re.UNICODE)
SPECIALS = ["<pad>", "<bos>", "<eos>"]


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges: list[tuple[int, int]] = merges or []
        self._rebuild()

    def _rebuild(self) -> None:
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        base = 256 + len(self.merges)
        self.special_ids = {name: base + i for i, name in enumerate(SPECIALS)}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(SPECIALS)

    @property
    def pad_id(self) -> int:
        return self.special_ids["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.special_ids["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.special_ids["<eos>"]

    @staticmethod
    def _merge(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                out.append(new_id); i += 2
            else:
                out.append(ids[i]); i += 1
        return tuple(out)

    @classmethod
    def train(cls, text: str, vocab_size: int = 600) -> "BPETokenizer":
        n_merges = max(0, vocab_size - 256 - len(SPECIALS))
        words = Counter(tuple(w.encode("utf-8")) for w in _SPLIT.findall(text))
        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            pairs: Counter = Counter()
            for w, c in words.items():
                for a, b in zip(w, w[1:]):
                    pairs[(a, b)] += c
            if not pairs:
                break
            best, count = pairs.most_common(1)[0]
            if count < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            words = _merge_all(words, best, new_id, cls._merge)
        return cls(merges)

    def _encode_word(self, word: str) -> list[int]:
        if word in self._cache:
            return self._cache[word]
        ids = list(word.encode("utf-8"))
        while len(ids) > 1:
            pairs = {(a, b) for a, b in zip(ids, ids[1:])}
            best = min(pairs, key=lambda p: self.rank.get(p, 1 << 30))
            if best not in self.rank:
                break
            ids = list(self._merge(tuple(ids), best, 256 + self.rank[best]))
        self._cache[word] = ids
        return ids

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        out = [self.bos_id] if bos else []
        for w in _SPLIT.findall(text):
            out.extend(self._encode_word(w))
        if eos:
            out.append(self.eos_id)
        return out

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids if i in self.vocab)
        return data.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"type": "byte-bpe", "merges": self.merges, "specials": SPECIALS}),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(m) for m in data["merges"]])


def _merge_all(words: Counter, pair: tuple[int, int], new_id: int, merge) -> Counter:
    out: Counter = Counter()
    for w, c in words.items():
        out[merge(w, pair, new_id) if len(w) > 1 else w] += c
    return out
