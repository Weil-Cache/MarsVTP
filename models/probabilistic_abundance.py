import torch
import torch.nn as nn
import torch.nn.functional as F


class ProbabilisticAbundanceHead(nn.Module):
    """Build a per-pixel Dirichlet abundance posterior from channel-first maps."""

    def __init__(
        self,
        kappa_min=1e-3,
        kappa_max=1e3,
        alpha_eps=1e-6,
        reliability_reference=10.0,
    ):
        super().__init__()
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)
        self.alpha_eps = float(alpha_eps)
        self.reliability_reference = float(reliability_reference)
        if self.kappa_min <= 0.0:
            raise ValueError("kappa_min must be positive")
        if self.kappa_max <= self.kappa_min:
            raise ValueError("kappa_max must be greater than kappa_min")
        if self.alpha_eps <= 0.0:
            raise ValueError("alpha_eps must be positive")
        if self.reliability_reference <= 0.0:
            raise ValueError("reliability_reference must be positive")

    def forward(self, abundance_logits, concentration_raw, sample=True):
        if abundance_logits.ndim != 4:
            raise ValueError(
                f"Expected abundance logits shape N x M x H x W, got {tuple(abundance_logits.shape)}"
            )
        expected_kappa_shape = (
            abundance_logits.shape[0],
            1,
            abundance_logits.shape[2],
            abundance_logits.shape[3],
        )
        if tuple(concentration_raw.shape) != expected_kappa_shape:
            raise ValueError(
                f"Expected concentration shape {expected_kappa_shape}, got {tuple(concentration_raw.shape)}"
            )

        mu = torch.softmax(abundance_logits, dim=1)
        kappa = (F.softplus(concentration_raw) + self.kappa_min).clamp(
            min=self.kappa_min,
            max=self.kappa_max,
        )
        alpha = (mu * kappa + self.alpha_eps).clamp_min(self.alpha_eps)

        # torch.distributions.Dirichlet treats the final dimension as the event.
        if sample:
            alpha_event_last = alpha.movedim(1, -1)
            abundance_sample = torch.distributions.Dirichlet(alpha_event_last).rsample().movedim(-1, 1)
        else:
            abundance_sample = mu

        alpha_total = alpha.sum(dim=1, keepdim=True)
        posterior_variance = (
            alpha * (alpha_total - alpha) / (alpha_total.square() * (alpha_total + 1.0))
        ).mean(dim=1, keepdim=True)
        reliability_reference = kappa.new_tensor(self.reliability_reference)
        uncertainty = reliability_reference / (kappa + reliability_reference)
        reliability = kappa / (kappa + reliability_reference)
        mixedness_entropy = -(mu * torch.log(mu.clamp_min(self.alpha_eps))).sum(dim=1, keepdim=True)
        max_entropy = torch.log(mu.new_tensor(float(mu.shape[1])))
        mixedness_entropy_normalized = mixedness_entropy / max_entropy.clamp_min(self.alpha_eps)

        return {
            "mu": mu,
            "kappa": kappa,
            "alpha": alpha,
            "a_sample": abundance_sample,
            "uncertainty": uncertainty,
            "reliability": reliability,
            "posterior_variance": posterior_variance,
            "mixedness_entropy": mixedness_entropy,
            "mixedness_entropy_normalized": mixedness_entropy_normalized,
        }
