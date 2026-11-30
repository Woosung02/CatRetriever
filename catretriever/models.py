"""Two projection heads compatible with the released CatRetriever checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F


class Projector(nn.Module):
    def __init__(self, in_dim=128, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim)
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def load_projectors(checkpoint, device):
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    query = Projector().to(device).eval()
    bulk = Projector().to(device).eval()
    query.load_state_dict(weights["query_state"])
    bulk.load_state_dict(weights["bulk_state"])
    return query, bulk
