"""Lightweight lexical (BM25) leg for hybrid retrieval.

Chinese text is indexed with character bigrams, so no tokenizer / extra
dependency is needed. ASCII words and digits are kept verbatim, which makes
exact matching of model names, codes and numbers work well.

The lexical leg complements the dense WeMM leg: dense vectors blur rare
tokens (product names, award titles, numbers), BM25 catches them exactly.
Used together with Reciprocal Rank Fusion (RRF, k=60).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

_ASCII = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> List[str]:
    """Lower-cased ASCII words + Chinese character bigrams (+ unigrams)."""
    if not text:
        return []
    low = str(text).lower()
    tokens: List[str] = [m.group() for m in _ASCII.finditer(low)]
    for seg in _CJK.findall(low):
        # Unigrams keep single-character queries usable; bigrams carry the
        # discriminative signal for Chinese (they are far less ambiguous).
        tokens.extend(seg)
        tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return tokens


def document_text(entry: Dict[str, Any]) -> str:
    """Best-effort lexical representation of a chunk record."""
    parts: List[str] = []
    for key in ("content", "transcript", "preview", "source_name"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    # Deduplicate while preserving order (content often embeds transcript).
    seen = set()
    unique: List[str] = []
    for part in parts:
        if part not in seen:
            seen.add(part)
            unique.append(part)
    return "\n".join(unique)


class CharBM25:
    """Minimal BM25 over character n-grams, no third-party dependencies.

    Uses an inverted index (term -> [(doc_id, tf), ...]) so query cost scales
    with the number of matching documents rather than the whole corpus.
    """

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(documents)
        self.doc_len: List[int] = []
        postings: Dict[str, List[Tuple[int, int]]] = {}
        df: Counter = Counter()
        for idx, doc in enumerate(documents):
            counts = Counter(tokenize(doc))
            self.doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                postings.setdefault(term, []).append((idx, tf))
            df.update(counts.keys())
        self.postings = postings
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: str) -> List[float]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.n:
            return [0.0] * self.n
        q_counts = Counter(q_tokens)
        out = [0.0] * self.n
        # Only visit documents that contain the query term (inverted index).
        for term, qtf in q_counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            q_factor = min(qtf, 2)
            for doc_id, tf in self.postings.get(term, ()):
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * self.doc_len[doc_id] / self.avgdl
                )
                out[doc_id] += idf * (tf * (self.k1 + 1.0)) / denom * q_factor
        return out

    def search(self, query: str, top_n: int = 20) -> List[Tuple[int, float]]:
        """Return (index, score) pairs with a positive score, best first."""
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]

    @classmethod
    def from_entries(cls, entries: Sequence[Dict[str, Any]], **kwargs: Any) -> "CharBM25":
        return cls([document_text(e) for e in entries], **kwargs)
