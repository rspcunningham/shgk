from __future__ import annotations

import numpy as np

from shgk_analysis import sae


def sparse_mixtures(rows: int, concepts: int, dimensions: int, active: int) -> np.ndarray:
    """Vectors that really are sums of a few directions from a hidden set."""
    random = np.random.default_rng(0)
    hidden = random.normal(size=(concepts, dimensions)).astype(np.float32)
    hidden /= np.linalg.norm(hidden, axis=1, keepdims=True)
    data = np.zeros((rows, dimensions), dtype=np.float32)
    for row in data:
        chosen = random.choice(concepts, active, replace=False)
        row += random.uniform(0.5, 1.5, active).astype(np.float32) @ hidden[chosen]
    return data


def test_training_explains_data_built_from_a_few_directions():
    data = sparse_mixtures(rows=4000, concepts=12, dimensions=32, active=2)
    explained = []

    dictionary = sae.train(
        data, concepts=12, active=2, epochs=40, batch=256, report=lambda _, e: explained.append(e)
    )

    assert dictionary.directions.shape == (12, 32)
    assert np.allclose(np.linalg.norm(dictionary.directions, axis=1), 1, atol=1e-5)
    assert explained[-1] > explained[0]
    assert explained[-1] > 0.8


def test_activations_are_the_strongest_concepts_first():
    data = sparse_mixtures(rows=500, concepts=12, dimensions=32, active=2)
    dictionary = sae.train(data, concepts=12, active=3, epochs=2, batch=256)

    concepts, strengths = sae.activations(dictionary, data, active=3)

    assert concepts.shape == strengths.shape == (500, 3)
    assert (strengths >= 0).all()
    assert (np.diff(strengths, axis=1) <= 0).all()
    assert all(len(set(row)) == 3 for row in concepts)


def test_a_dictionary_survives_saving(tmp_path):
    data = sparse_mixtures(rows=300, concepts=6, dimensions=16, active=2)
    dictionary = sae.train(data, concepts=6, active=2, epochs=1, batch=128)

    dictionary.save(tmp_path / "nested" / "dictionary.npz")
    loaded = sae.Dictionary.load(tmp_path / "nested" / "dictionary.npz")

    assert np.array_equal(loaded.directions, dictionary.directions)
    assert np.array_equal(loaded.mean, dictionary.mean)


def test_without_removes_directions_that_overlap_each_other():
    random = np.random.default_rng(1)
    embeddings = random.normal(size=(50, 16)).astype(np.float32)
    directions = random.normal(size=(3, 16)).astype(np.float32)

    flattened = sae.without(embeddings, directions)

    assert np.allclose(flattened @ directions.T, 0, atol=1e-5)
    assert np.allclose(np.linalg.norm(flattened, axis=1), 1, atol=1e-5)


def test_without_nothing_changes_nothing():
    embeddings = np.ones((4, 8), dtype=np.float32)

    assert sae.without(embeddings, np.empty((0, 8), dtype=np.float32)) is embeddings
