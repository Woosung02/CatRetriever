"""Model definitions for bulk-surface contrastive retrieval.

The Projector definition must match the one used when the checkpoint was trained.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Projector(nn.Module):
    """Projection head used for both query/slab and bulk embeddings.

    This matches the original training code:
      Linear(128 -> 256) -> ReLU -> Linear(256 -> 128) -> L2 normalize
    """

    def __init__(self, in_dim: int = 128, hidden: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)
