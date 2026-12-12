from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from shgk_analysis import outputs


@pytest.fixture(autouse=True)
def written_elsewhere(tmp_path, monkeypatch):
    for name in ("COORDINATES", "PAGE_COORDINATES", "ACTIVATIONS", "PAGE_ACTIVATIONS"):
        monkeypatch.setattr(outputs, name, tmp_path / getattr(outputs, name).name)


def test_the_page_gets_the_count_then_every_place_then_every_id():
    ids = pa.chunked_array([[3, 7], [448_686]], type=pa.int64())
    places = np.array([[-1, 0.5], [0.25, -0.75], [1, 0]], dtype=np.float64)

    outputs.write_coordinates(ids, places)

    page = outputs.PAGE_COORDINATES.read_bytes()
    assert np.frombuffer(page, "<u4", count=1)[0] == 3
    assert np.frombuffer(page, "<f4", count=6, offset=4).tolist() == [-1, 0.5, 0.25, -0.75, 1, 0]
    assert np.frombuffer(page, "<i4", offset=4 + 6 * 4).tolist() == [3, 7, 448_686]
    table = pq.read_table(outputs.COORDINATES)
    assert table.column("id").to_pylist() == [3, 7, 448_686]
    assert table.column("y").to_pylist() == [0.5, -0.75, 0]


def test_the_page_gets_no_concept_where_a_slot_has_no_strength():
    ids = pa.chunked_array([[3, 7]], type=pa.int64())
    concepts = np.array([[5, 1023, 2], [9, 0, 4]])
    strengths = np.array([[2.5, 1.0, 0.0], [0.5, 0.25, 0.0]], dtype=np.float32)

    outputs.write_activations(ids, concepts, strengths)

    page = np.fromfile(outputs.PAGE_ACTIVATIONS, "<u2").reshape(2, 3)
    assert page.tolist() == [[5, 1023, outputs.EMPTY], [9, 0, outputs.EMPTY]]
    read_concepts, read_strengths = outputs.read_activations()
    assert read_concepts.tolist() == concepts.tolist()
    assert read_strengths.tolist() == strengths.tolist()
