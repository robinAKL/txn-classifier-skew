"""A small bag-of-n-grams classifier.

Character 3-5 grams and whole words are hashed into a fixed number of
buckets and averaged by an EmbeddingBag, then a linear layer scores the
categories. The embedding table is sparse: a batch touches a few thousand of
its 262,144 rows, so only those rows get gradients and optimiser updates.
A training run takes a few seconds on a CPU, short enough to watch.
"""

from __future__ import annotations

import zlib

import torch
from torch import nn


def features(text: str, buckets: int) -> list[int]:
    """Hashed ids for the words and character n-grams of one model text."""
    ids = []
    for word in text.split():
        ids.append(zlib.crc32(f"w:{word}".encode()) % buckets)
        padded = f"<{word}>"
        for n in (3, 4, 5):
            for i in range(len(padded) - n + 1):
                ids.append(zlib.crc32(f"c:{padded[i:i + n]}".encode()) % buckets)
    return ids or [0]


def batch(texts: list[str], buckets: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten a list of texts into the (ids, offsets) pair EmbeddingBag reads."""
    ids, offsets = [], []
    for text in texts:
        offsets.append(len(ids))
        ids.extend(features(text, buckets))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class TxnClassifier(nn.Module):
    def __init__(self, buckets: int, dim: int, n_classes: int, dropout: float = 0.2):
        super().__init__()
        self.buckets = buckets
        self.embed = nn.EmbeddingBag(buckets, dim, mode="mean", sparse=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(dim, n_classes)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.out(self.drop(self.embed(ids, offsets)))


def optimisers(model: nn.Module, lr: float) -> list[torch.optim.Optimizer]:
    """SparseAdam for the sparse embedding table, Adam for everything else."""
    sparse = [p for n, p in model.named_parameters() if n.endswith("embed.weight")]
    dense = [p for n, p in model.named_parameters() if not n.endswith("embed.weight")]
    return [torch.optim.SparseAdam(sparse, lr=lr), torch.optim.Adam(dense, lr=lr)]
