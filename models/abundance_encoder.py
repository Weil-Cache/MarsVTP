import torch.nn as nn
import torch.nn.functional as F


class AbundanceFeatureEncoder(nn.Module):
    def __init__(self, num_endmembers, embedding_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_endmembers, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, abundance):
        return F.normalize(self.net(abundance), dim=-1)
