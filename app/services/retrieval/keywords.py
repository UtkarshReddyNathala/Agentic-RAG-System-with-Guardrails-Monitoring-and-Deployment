"""
Keyword search (BM25).

Meaning search (embeddings) can miss exact text such as `batch/v1`, `*/15 * * * *` or `./hack/vpa-up.sh`.
Keyword search catches them because it matches the words themselves.

Each word is turned into a number (its id) with a weight. Qdrant stores these as a "sparse vector"
and adds the last part of BM25 by itself: rare words count more than common ones.
"""

import re
import zlib
from collections import Counter

from qdrant_client import models

STOP_WORDS = set(
    "a an and are as at be by can do does for from has have how i in is it its of on or that the their "
    "this to was what when where which who why will with you your".split()
)
AVERAGE_CHUNK_WORDS = (
    55  # average number of words in a child piece (BM25 uses it so long pieces don't win just by size)
)


def tokenize(text: str) -> list[str]:
    """Splits text into lowercase words, keeping commands like batch/v1 and job-wq-2 as one word."""
    words = re.findall(r"[a-z0-9]+(?:[-_./:@][a-z0-9]+)*", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def _term_id(word: str) -> int:
    """Turns a word into a number. The same word always gets the same number."""
    return zlib.crc32(word.encode())


def document_vector(text: str, k1: float = 1.2, b: float = 0.75) -> models.SparseVector:
    """Keyword weights for one stored piece: a word that appears more often gets a higher weight."""
    counts = Counter(tokenize(text))
    length = sum(counts.values())
    weights = {
        _term_id(w): n * (k1 + 1) / (n + k1 * (1 - b + b * length / AVERAGE_CHUNK_WORDS)) for w, n in counts.items()
    }
    return models.SparseVector(indices=list(weights), values=list(weights.values()))


def query_vector(text: str) -> models.SparseVector:
    """Keyword vector for a question: every word gets weight 1, and Qdrant adds the rare-word bonus."""
    ids = sorted({_term_id(word) for word in tokenize(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))
