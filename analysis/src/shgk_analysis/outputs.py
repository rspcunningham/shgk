"""Where each step leaves its results.

What the web page shows is written into the site, to be served beside it. The
dictionary's weights are only needed by later steps here, so they stay local.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
PUBLISHED = ROOT / "web" / "data"
LOCAL = ROOT / "data"

# id, concepts, strengths: the concepts active on each question, strongest first.
ACTIVATIONS = PUBLISHED / "activations.parquet"
# One entry per concept in use: id, name, kind, description, questions, examples.
CONCEPTS = PUBLISHED / "concepts.json"
# id, x, y: each question's place on the map, within -1 to 1.
COORDINATES = PUBLISHED / "coordinates.parquet"
# The trained dictionary: mean, encoder, bias, directions.
DICTIONARY = LOCAL / "dictionary.npz"
FIGURE = LOCAL / "map.png"


def write_table(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def read_activations() -> tuple[np.ndarray, np.ndarray]:
    """Concept numbers and strengths, one row per question, in id order."""
    table = pq.read_table(ACTIVATIONS)
    width = table.schema.field("concepts").type.list_size

    def matrix(name: str) -> np.ndarray:
        return table.column(name).combine_chunks().flatten().to_numpy().reshape(-1, width)

    return matrix("concepts"), matrix("strengths")


def read_concepts() -> list[dict]:
    return json.loads(CONCEPTS.read_text())


def write_concepts(concepts: list[dict]) -> None:
    CONCEPTS.parent.mkdir(parents=True, exist_ok=True)
    CONCEPTS.write_text(json.dumps(concepts, ensure_ascii=False, indent=1) + "\n")
