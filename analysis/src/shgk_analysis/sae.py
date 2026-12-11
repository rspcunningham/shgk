"""A dictionary of concepts, learned with a top-k sparse autoencoder.

Every embedding is rebuilt as the sum of a few directions out of a learned set.
Each direction is a concept, and the few that rebuild a question are the
concepts that question has. A question about a footballer's song has both
football and music, which a single position on a map cannot say.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Dictionary:
    mean: np.ndarray  # subtracted from an embedding before it is encoded
    encoder: np.ndarray  # dimensions x concepts
    bias: np.ndarray  # one per concept
    directions: np.ndarray  # concepts x dimensions, each of unit length

    def save(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.__dict__)

    @classmethod
    def load(cls, path) -> Dictionary:
        with np.load(path) as stored:
            return cls(**{name: stored[name] for name in stored.files})


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _encode(centred, encoder, bias, active: int):
    """The strongest ``active`` concepts of each row and how strongly each is present."""
    return torch.relu(centred @ encoder + bias).topk(active, dim=1)


def train(
    embeddings: np.ndarray,
    *,
    concepts: int,
    active: int,
    epochs: int,
    batch: int = 4096,
    seed: int = 0,
    report: Callable[[int, float], None] | None = None,
) -> Dictionary:
    """Learn ``concepts`` directions such that ``active`` of them rebuild each embedding.

    ``report`` is called after each epoch with its number and the share of the
    embeddings' variance the dictionary explained during it.
    """
    torch.manual_seed(seed)
    on = device()
    data = torch.from_numpy(embeddings).to(on)
    mean = data.mean(0)
    data = data - mean
    variance = data.pow(2).sum(1).mean().item()

    directions = torch.nn.functional.normalize(
        torch.randn(concepts, data.shape[1], device=on), dim=1
    ).requires_grad_()
    # Starting the encoder as the mirror of the directions means every concept
    # responds to something from the first step, so none is left unused.
    encoder = directions.detach().T.clone().requires_grad_()
    bias = torch.zeros(concepts, device=on, requires_grad=True)
    optimiser = torch.optim.Adam([directions, encoder, bias], lr=1e-3)

    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(data), device=on)
        lost = 0.0
        for start in range(0, len(data), batch):
            rows = data[order[start : start + batch]]
            strengths, chosen = _encode(rows, encoder, bias, active)
            rebuilt = torch.einsum("bk,bkd->bd", strengths, directions[chosen])
            loss = (rebuilt - rows).pow(2).sum(1).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            with torch.no_grad():
                # Unit length keeps a strength comparable from one concept to the next.
                directions.copy_(torch.nn.functional.normalize(directions, dim=1))
            lost += loss.item() * len(rows)
        if report:
            report(epoch, 1 - lost / len(data) / variance)

    return Dictionary(
        mean=mean.cpu().numpy(),
        encoder=encoder.detach().cpu().numpy(),
        bias=bias.detach().cpu().numpy(),
        directions=directions.detach().cpu().numpy(),
    )


def activations(
    dictionary: Dictionary, embeddings: np.ndarray, *, active: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each embedding's ``active`` concepts, strongest first, and their strengths.

    A strength of zero means fewer than ``active`` concepts responded at all.
    """
    on = device()
    mean = torch.from_numpy(dictionary.mean).to(on)
    encoder = torch.from_numpy(dictionary.encoder).to(on)
    bias = torch.from_numpy(dictionary.bias).to(on)
    concepts, strengths = [], []
    with torch.no_grad():
        for start in range(0, len(embeddings), 16384):
            rows = torch.from_numpy(embeddings[start : start + 16384]).to(on) - mean
            strength, chosen = _encode(rows, encoder, bias, active)
            concepts.append(chosen.cpu().numpy())
            strengths.append(strength.cpu().numpy())
    return np.concatenate(concepts), np.concatenate(strengths)


def without(embeddings: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """The embeddings with every trace of the given directions taken out, at unit length.

    Two questions on the same subject then sit together however each is worded,
    where before a shared format could pull unrelated questions together.
    """
    if not len(directions):
        return embeddings
    basis, _ = np.linalg.qr(directions.T.astype(np.float32))
    flattened = embeddings - (embeddings @ basis) @ basis.T
    return flattened / np.linalg.norm(flattened, axis=1, keepdims=True)
