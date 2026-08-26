"""
Retrieval over the vocabulary and the mapping specification.

Embedder is an interface. The default is offline and deterministic (hashed
character n-grams, cosine over L2-normalised vectors) so the repo runs with no
network and no model download. It is a real vector index — HNSW/IVF and a hosted
store are swaps behind the same interface, not a rewrite.

Why hybrid: dense retrieval is poor at exact tokens, and clinical work is full of
them — E11.9, 4548-4, RxNorm ids. BM25 catches those; dense catches paraphrase.
Fused with Reciprocal Rank Fusion.
"""
from __future__ import annotations
import hashlib, math, re
from collections import Counter
from dataclasses import dataclass


class Embedder:
    dim = 256
    def embed(self, text: str) -> list[float]:
        raise NotImplementedError


class HashingEmbedder(Embedder):
    """Deterministic, dependency-free. Swap for a real model in production.

    NOTE the use of blake2b rather than the builtin `hash()`. Python salts string
    hashing per process (PYTHONHASHSEED), so `hash()` here made every embedding
    different on every run: retrieval order changed, the prompt text changed, and
    the eval suite scored 6 or 7 gate failures at random from an identical input.
    A retrieval layer that is not byte-stable makes every downstream eval number
    unreproducible, which is worse than a retrieval layer that is merely bad.
    """
    def __init__(self, dim: int = 256):
        self.dim = dim

    @staticmethod
    def _h(gram: str) -> int:
        return int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")

    def embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        t = re.sub(r"\s+", " ", text.lower()).strip()
        grams = [t[i:i+4] for i in range(max(1, len(t) - 3))]
        for g in grams:
            v[self._h(g) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def _tok(s: str):
    return re.findall(r"[a-z0-9.\-]+", s.lower())


@dataclass
class Doc:
    id: str
    text: str
    meta: dict


class HybridIndex:
    """Dense + BM25, fused with RRF. Metadata filtering applied BEFORE search."""
    def __init__(self, embedder: Embedder | None = None, k_rrf: int = 60):
        self.embedder = embedder or HashingEmbedder()
        self.k_rrf = k_rrf
        self.docs: list[Doc] = []
        self._vecs: list[list[float]] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()

    def add(self, doc: Doc):
        self.docs.append(doc)
        self._vecs.append(self.embedder.embed(doc.text))
        tf = Counter(_tok(doc.text))
        self._tf.append(tf)
        for term in tf:
            self._df[term] += 1

    def _bm25(self, q, idxs, k1=1.5, b=0.75):
        N = len(self.docs) or 1
        avgdl = sum(sum(t.values()) for t in self._tf) / N
        out = {}
        for i in idxs:
            tf, dl, s = self._tf[i], sum(self._tf[i].values()), 0.0
            for term in _tok(q):
                if term not in tf:
                    continue
                idf = math.log(1 + (N - self._df[term] + 0.5) / (self._df[term] + 0.5))
                s += idf * (tf[term] * (k1 + 1)) / (tf[term] + k1 * (1 - b + b * dl / (avgdl or 1)))
            out[i] = s
        return out

    def search(self, query: str, k: int = 5, where: dict | None = None):
        idxs = [i for i, d in enumerate(self.docs)
                if not where or all(d.meta.get(kk) == vv for kk, vv in where.items())]
        if not idxs:
            return []
        qv = self.embedder.embed(query)
        dense = sorted(idxs, key=lambda i: -_cos(qv, self._vecs[i]))
        sparse = sorted(idxs, key=lambda i: -self._bm25(query, idxs).get(i, 0))
        rr = {}
        for rank, i in enumerate(dense):
            rr[i] = rr.get(i, 0) + 1 / (self.k_rrf + rank + 1)
        for rank, i in enumerate(sparse):
            rr[i] = rr.get(i, 0) + 1 / (self.k_rrf + rank + 1)
        top = sorted(rr, key=lambda i: -rr[i])[:k]
        return [(self.docs[i], rr[i]) for i in top]
