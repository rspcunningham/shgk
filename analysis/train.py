"""Learn the dictionary of concepts and record which concepts each question has.

    uv run train.py

Concepts come out numbered, not named; label.py names them. Training again
renumbers them, so label.py and project.py must be run again after it.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa

from shgk_analysis import corpus, outputs, sae

# How many concepts the dictionary holds. More splits subjects finer.
CONCEPTS = 1024
# How many concepts describe one question.
ACTIVE = 8
EPOCHS = 30


def fixed_lists(matrix: np.ndarray) -> pa.FixedSizeListArray:
    return pa.FixedSizeListArray.from_arrays(pa.array(matrix.reshape(-1)), matrix.shape[1])


def main() -> int:
    embeddings = corpus.embeddings()
    print(f"{len(embeddings):,} questions")

    dictionary = sae.train(
        embeddings,
        concepts=CONCEPTS,
        active=ACTIVE,
        epochs=EPOCHS,
        report=lambda epoch, explained: print(
            f"epoch {epoch} of {EPOCHS}: {explained:.1%} of variance explained"
        ),
    )
    dictionary.save(outputs.DICTIONARY)

    concepts, strengths = sae.activations(dictionary, embeddings, active=ACTIVE)
    outputs.write_table(
        outputs.ACTIVATIONS,
        pa.table(
            {
                "id": corpus.columns("id").column("id"),
                "concepts": fixed_lists(concepts.astype(np.uint16)),
                "strengths": fixed_lists(strengths.astype(np.float32)),
            }
        ),
    )
    used = len(np.unique(concepts[strengths > 0]))
    print(f"{used} of {CONCEPTS} concepts in use")
    print(outputs.ACTIVATIONS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
