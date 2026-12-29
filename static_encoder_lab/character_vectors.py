"""Character vectors that extend any sentence encoder for one language pair.

The weights come from two monolingual collections. No translations, training or
vocabulary are needed. The joined vectors have equal length, so an ordinary
nearest neighbour index returns the same order as the sum of both similarities.
"""
from __future__ import annotations

from pathlib import Path
import unicodedata
import zlib

import numpy as np

HITS = 8
_MASK = 2**64


def _features(text: str, buckets: int) -> list[int]:
    out = []
    for word in unicodedata.normalize("NFKC", text).casefold().split():
        word = f" {word} "
        for n in (3, 4, 5):
            out.extend(zlib.crc32(word[i:i + n].encode()) % buckets for i in range(max(1, len(word) - n + 1)))
    return out


def _directions(buckets: int, dimension: int):
    """Eight signed coordinates of every feature, given by a hash function."""
    seeds, columns, signs = np.arange(1, buckets + 1, dtype=np.uint64), [], []
    for k in range(HITS):
        h = (seeds + np.uint64((k + 1) * 0x9E3779B97F4A7C15 % _MASK)) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(31)
        h *= np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(29)
        columns.append((h % np.uint64(dimension)).astype(np.int64))
        signs.append(1.0 - 2.0 * ((h >> np.uint64(40)) & np.uint64(1)).astype(float))
    return np.stack(columns, axis=1), np.stack(signs, axis=1)


def _unit(x):
    x = np.asarray(x, dtype=float)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1)


class CharacterVectors:
    """Weights of one language pair. Create with :meth:`fit` or :meth:`load`."""

    def __init__(self, weights, dimension: int = 1024):
        self.weights = np.asarray(weights, dtype=np.float32)
        if self.weights.ndim != 1 or not len(self.weights) or not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError("weights must be a non-empty vector of finite non-negative numbers")
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.dimension = int(dimension)
        self._columns, self._signs = _directions(len(self.weights), self.dimension)

    @classmethod
    def fit(cls, left, right, *, buckets: int = 262144, dimension: int = 1024, balance: bool = True):
        """left and right are articles in the two languages; they need not be translations."""
        counts, present, total = [], np.zeros(buckets), 0
        for texts in (left, right):
            if isinstance(texts, (str, bytes)):
                raise TypeError("pass a collection of texts, not one string")
            count, seen = np.zeros(buckets), 0
            for text in texts:
                ids = np.array(_features(text, buckets), dtype=np.int64)
                np.add.at(count, ids, 1)
                present[np.unique(ids)] += 1
                seen += 1
            if not seen:
                raise ValueError("both collections need at least one text")
            counts.append(count)
            total += seen
        weight = 1 + np.log((total + 1) / (present + 1))
        if balance:
            a, b = [(n + 1) / (n.sum() + buckets) for n in counts]
            weight = weight * 2 * np.sqrt(a * b) / (a + b)
        return cls(weight, dimension)

    def encode(self, texts) -> np.ndarray:
        """Unit vectors; a text without features gives a zero vector."""
        if isinstance(texts, (str, bytes)):
            raise TypeError("pass a list of texts, not one string")
        out = np.zeros((len(texts), self.dimension))
        for row, text in zip(out, texts):
            ids = np.array(_features(text, len(self.weights)), dtype=np.int64)
            if len(ids):
                row += np.bincount(self._columns[ids].ravel(), (self._signs[ids] * self.weights[ids, None]).ravel(), self.dimension)
        return _unit(out).astype(np.float32)

    def scale(self, left, right, left_vectors, right_vectors, *, strength: float = 0.25) -> float:
        """Weight of the character vector, from unrelated sentences and their encoder vectors. No labels are used."""
        own = (self.encode(left) @ self.encode(right).T).std()
        encoder = (_unit(left_vectors) @ _unit(right_vectors).T).std()
        if own == 0:
            raise ValueError("the sentences share no features, the scale is undefined")
        return float(strength * encoder / own)

    def join(self, encoder_vectors, texts, scale: float) -> np.ndarray:
        """Vectors for one inner-product index: [encoder; sqrt(scale) * character vector]."""
        if scale < 0:
            raise ValueError("scale must be non-negative")
        if len(encoder_vectors) != len(texts):
            raise ValueError("one encoder vector per text is required")
        return np.hstack([_unit(encoder_vectors), np.sqrt(scale) * self.encode(texts)]).astype(np.float32)

    def save(self, path) -> None:
        """Half-precision weights, 512 KiB for the default number of features."""
        with Path(path).open("wb") as f:
            np.savez(f, weights=self.weights.astype(np.float16), dimension=self.dimension)

    @classmethod
    def load(cls, path) -> "CharacterVectors":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["weights"], int(data["dimension"]))


def remove_language(vectors, unlabelled, directions: int = 2) -> np.ndarray:
    """LIR (Yang et al., 2021): drop the leading directions of unlabelled sentences of the same language."""
    unlabelled, vectors = _unit(unlabelled), _unit(vectors)
    if not 1 <= directions < unlabelled.shape[1]:
        raise ValueError("directions must lie between 1 and the vector size")
    basis = np.linalg.eigh(unlabelled.T @ unlabelled)[1][:, -directions:]
    return _unit(vectors - (vectors @ basis) @ basis.T).astype(np.float32)
