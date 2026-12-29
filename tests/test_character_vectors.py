import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Weights by hand, one-index equivalence, label-free scale, storage, bad input."""
import numpy as np
import pytest

from static_encoder_lab.character_vectors import CharacterVectors, _features, remove_language

LEFT = ["кызь пу", "кызь но пужым", "ву но му"]
RIGHT = ["коз пу", "коз да пожӧм", "ва да му"]


def test_weight_follows_both_formulas():
    size = 4096
    model = CharacterVectors.fit(LEFT, RIGHT, buckets=size, dimension=64)
    ids = [[_features(t, size) for t in side] for side in (LEFT, RIGHT)]
    for j in (_features("пу", size)[0], _features("кызь", size)[0]):
        n = [sum(r.count(j) for r in side) for side in ids]
        p = [(n[k] + 1) / (sum(map(len, ids[k])) + size) for k in (0, 1)]
        docs = sum(j in r for side in ids for r in side)
        expected = 2 * np.sqrt(p[0] * p[1]) / (p[0] + p[1]) * (1 + np.log(7 / (docs + 1)))
        assert model.weights[j] == pytest.approx(expected, rel=1e-6)


def test_balance_only_lowers_one_sided_features():
    plain = CharacterVectors.fit(LEFT, RIGHT, buckets=4096, balance=False)
    model = CharacterVectors.fit(LEFT, RIGHT, buckets=4096)
    ratio = model.weights / plain.weights
    assert ratio.max() <= 1 + 1e-6
    assert ratio[_features("кызь", 4096)[0]] < ratio[_features("пу", 4096)[0]]


def test_joined_index_equals_sum_of_scores():
    rng = np.random.default_rng(3)
    model = CharacterVectors.fit(LEFT, RIGHT, buckets=4096, dimension=128)
    x, y = rng.normal(size=(3, 16)), rng.normal(size=(3, 16))
    scale = model.scale(LEFT, RIGHT, x, y)
    a, b = model.join(x, LEFT, scale), model.join(y, RIGHT, scale)
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    assert np.allclose(a @ b.T, unit(x) @ unit(y).T + scale * model.encode(LEFT) @ model.encode(RIGHT).T, atol=1e-5)
    assert np.allclose(np.linalg.norm(a, axis=1), np.linalg.norm(a[0])) and np.allclose(np.linalg.norm(b, axis=1), np.linalg.norm(a[0]))
    assert model.scale(LEFT, RIGHT, x, y, strength=0.5) == pytest.approx(2 * scale)


def test_saved_weights_keep_vectors(tmp_path):
    model = CharacterVectors.fit(LEFT, RIGHT, dimension=256)
    model.save(tmp_path / "pair.npz")
    again = CharacterVectors.load(tmp_path / "pair.npz")
    assert np.allclose(model.encode(LEFT), again.encode(LEFT), atol=1e-3)
    assert (tmp_path / "pair.npz").stat().st_size < 526_000


def test_language_direction_is_removed():
    rng = np.random.default_rng(5)
    shift = np.zeros(12); shift[0] = 5
    mono = rng.normal(size=(300, 12)) + shift
    out = remove_language(mono[:20], mono, 1)
    assert abs(out[:, 0]).max() < 0.1 and np.allclose(np.linalg.norm(out, axis=1), 1)


def test_bad_input():
    with pytest.raises(TypeError):
        CharacterVectors.fit("текст", RIGHT)
    with pytest.raises(ValueError):
        CharacterVectors.fit([], RIGHT)
    model = CharacterVectors.fit(LEFT, RIGHT, buckets=1024, dimension=32)
    assert not model.encode([""]).any()
    with pytest.raises(TypeError):
        model.encode("текст")
    with pytest.raises(ValueError):
        model.join(np.ones((2, 4)), LEFT, 1.0)
