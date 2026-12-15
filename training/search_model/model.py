"""The small search network: features -> 64 -> 64 -> 1 score per frontier."""
import torch
from torch import nn


class FrontierScorer(nn.Module):
    def __init__(self, n_features, mean, std, hidden=64):
        super().__init__()
        # Normalisation is stored inside the model, so the Pi can feed raw features.
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        """x: (..., n_features) raw features -> (...) one score per frontier."""
        return self.net((x - self.mean) / self.std).squeeze(-1)


def masked_logits(scores, mask):
    """Padding slots get a huge negative score so softmax gives them ~0."""
    return scores.masked_fill(~mask, -1e9)
