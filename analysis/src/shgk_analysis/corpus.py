"""The published corpus, read-only.

The analysis starts from what is on Hugging Face, the same file anyone else
would start from, and never from the pipeline's working database.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPOSITORY = "rspcunningham/shgk"
FILENAME = "questions.parquet"
DIMENSIONS = 1536


def path() -> Path:
    """The published file, downloaded on first use and kept by the Hugging Face cache."""
    return Path(hf_hub_download(REPOSITORY, FILENAME, repo_type="dataset"))


def columns(*names: str) -> pa.Table:
    """The named columns for every question, in id order."""
    return pq.read_table(path(), columns=list(names))


def embeddings() -> np.ndarray:
    """Every question's embedding, one row each, in id order."""
    file = pq.ParquetFile(path())
    out = np.empty((file.metadata.num_rows, DIMENSIONS), dtype=np.float32)
    row = 0
    for batch in file.iter_batches(batch_size=8192, columns=["embedding"]):
        values = batch.column("embedding").flatten().to_numpy(zero_copy_only=False)
        out[row : row + len(batch)] = values.reshape(len(batch), DIMENSIONS)
        row += len(batch)
    return out
