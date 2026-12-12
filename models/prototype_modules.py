import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicalPrototypeProjector(nn.Module):
    def __init__(self, num_endmembers, embedding_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_endmembers, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, class_abundance):
        return F.normalize(self.net(class_abundance.float()), dim=-1)


class TextAbundanceFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.tensor(0.0))

    def forward(self, text_proto, physical_proto):
        return F.normalize(text_proto + self.gamma * physical_proto, dim=-1)


class AbundanceConditionedSemanticAdapter(nn.Module):
    """Calibrate text using class composition and a shared bounded strength."""

    def __init__(self, num_endmembers, embedding_dim, rank=16):
        super().__init__()
        self.rank = int(rank)
        if self.rank <= 0:
            raise ValueError("prototype_adapter_rank must be positive")
        self.component_codes = nn.Parameter(torch.empty(num_endmembers, self.rank))
        self.text_down = nn.Linear(embedding_dim, self.rank, bias=False)
        self.abundance_norm = nn.LayerNorm(self.rank)
        self.text_norm = nn.LayerNorm(self.rank)
        self.residual_up = nn.Linear(self.rank, embedding_dim, bias=False)
        self.strength_logit = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.component_codes, std=0.02)
        nn.init.xavier_uniform_(self.text_down.weight)
        nn.init.normal_(self.residual_up.weight, std=1e-3)

    def strength(self):
        return 0.5 * torch.sigmoid(self.strength_logit)

    def forward(self, text_proto, class_abundance):
        abundance = class_abundance.float().clamp_min(0.0)
        abundance = abundance / abundance.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        composition_code = self.abundance_norm(abundance @ self.component_codes)
        text_code = self.text_norm(self.text_down(text_proto))
        residual = self.residual_up(F.gelu(composition_code * text_code))
        calibrated_text = F.normalize(
            text_proto + self.strength() * residual,
            dim=-1,
        )
        return calibrated_text, residual


class SemanticTangentRefiner(nn.Module):
    """Rotate the semantic anchor by a bounded observation tangent residual."""

    def __init__(self):
        super().__init__()
        self.strength_logit = nn.Parameter(torch.tensor(0.0))

    def strength(self):
        return 0.25 * torch.sigmoid(self.strength_logit)

    def forward(self, semantic_proto, observation_proto):
        semantic_proto = F.normalize(semantic_proto, dim=-1)
        observation_proto = F.normalize(observation_proto, dim=-1)
        parallel = (observation_proto * semantic_proto).sum(dim=-1, keepdim=True)
        residual = observation_proto - parallel * semantic_proto
        # Do not normalize the residual: preserve zero and small corrections.
        prototype = F.normalize(semantic_proto + self.strength() * residual, dim=-1)
        return prototype, residual


class PrototypeFusion(nn.Module):
    """Legacy fusion retained for the wo_unmixing ablation."""
    def __init__(self):
        super().__init__()
        self.eta = nn.Parameter(torch.tensor(0.0))

    def forward(self, visual_proto, text_abundance_proto):
        alpha = torch.sigmoid(self.eta)
        return F.normalize(alpha * visual_proto + (1.0 - alpha) * text_abundance_proto, dim=-1)
