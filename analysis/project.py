"""Place every question on the map: project the embeddings to two dimensions with UMAP.

    uv run project.py

Questions that are close in the embedding end up close on the map. The two
axes mean nothing in themselves, and neither does the distance between two
far-apart regions.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import umap

from shgk_analysis import corpus, outputs, sae

# How many nearest questions each one is pulled towards. Fewer breaks the map
# into small local groups; more smooths it into a few large regions.
NEIGHBOURS = 15
# How tightly neighbours may pack. Zero makes dense groups stand out.
MINIMUM_DISTANCE = 0.0
# Concepts of these kinds are taken out of the embeddings first, so the map
# arranges questions by subject and not by how they happen to be posed.
REMOVED_KINDS = ("format",)


def main() -> int:
    dictionary = sae.Dictionary.load(outputs.DICTIONARY)
    removed = [c["id"] for c in outputs.read_concepts() if c["kind"] in REMOVED_KINDS]
    embeddings = sae.without(corpus.embeddings(), dictionary.directions[removed])
    print(f"{len(embeddings):,} questions, {len(removed)} concepts removed")

    points = umap.UMAP(
        n_neighbors=NEIGHBOURS, min_dist=MINIMUM_DISTANCE, metric="cosine", verbose=True
    ).fit_transform(embeddings)
    # Centred and scaled to fit within -1 to 1, so a viewer needs no bounds.
    points -= (points.max(0) + points.min(0)) / 2
    points /= np.abs(points).max()

    outputs.write_table(
        outputs.COORDINATES,
        pa.table(
            {
                "id": corpus.columns("id").column("id"),
                "x": points[:, 0].astype(np.float32),
                "y": points[:, 1].astype(np.float32),
            }
        ),
    )
    print(outputs.COORDINATES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
