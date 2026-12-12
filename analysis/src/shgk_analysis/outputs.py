"""Where each step leaves its results.

What the web page shows is written into the site, to be served beside it, and
so are the two tables it is made from, which later steps here read. The
dictionary's weights are only needed by those steps, so they stay local.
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
# The two tables again as the page reads them: plain little-endian numbers, in
# id order, that a browser can use as they arrive without decoding anything.
# How many questions, as uint32; each one's x then y, as float32; each one's id, as int32.
PAGE_COORDINATES = PUBLISHED / "coordinates.bin"
# Each question's concepts, as uint16, with EMPTY where a slot holds none.
PAGE_ACTIVATIONS = PUBLISHED / "activations.bin"
EMPTY = 0xFFFF
# The trained dictionary: mean, encoder, bias, directions.
DICTIONARY = LOCAL / "dictionary.npz"
FIGURE = LOCAL / "map.png"


def write_table(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def write_coordinates(ids: pa.ChunkedArray, places: np.ndarray) -> None:
    """Each question's place on the map, one row of x and y for each id."""
    places = places.astype("<f4")
    write_table(COORDINATES, pa.table({"id": ids, "x": places[:, 0], "y": places[:, 1]}))
    with PAGE_COORDINATES.open("wb") as page:
        page.write(np.uint32(len(places)).astype("<u4").tobytes())
        page.write(places.tobytes())
        page.write(ids.to_numpy().astype("<i4").tobytes())


def write_activations(ids: pa.ChunkedArray, concepts: np.ndarray, strengths: np.ndarray) -> None:
    """The concepts active on each question and how strongly, one row of each for each id."""

    def lists(matrix: np.ndarray) -> pa.FixedSizeListArray:
        return pa.FixedSizeListArray.from_arrays(pa.array(matrix.reshape(-1)), matrix.shape[1])

    write_table(
        ACTIVATIONS,
        pa.table(
            {
                "id": ids,
                "concepts": lists(concepts.astype(np.uint16)),
                "strengths": lists(strengths.astype(np.float32)),
            }
        ),
    )
    # The page only asks whether a question has a concept, so it gets no
    # strengths. A slot with no strength holds no concept.
    np.where(strengths > 0, concepts, EMPTY).astype("<u2").tofile(PAGE_ACTIVATIONS)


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
