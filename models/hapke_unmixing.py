import torch
import torch.nn as nn

from .hapke_physics import hapke_reflectance
from .probabilistic_abundance import ProbabilisticAbundanceHead


class AbundanceEstimator(nn.Module):
    def __init__(self, num_bands, num_endmembers, hidden_dim=64, probabilistic=False, initial_kappa=10.0):
        super().__init__()
        self.probabilistic = bool(probabilistic)
        self.net = nn.Sequential(
            nn.Conv2d(num_bands, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, num_endmembers, kernel_size=1),
        )
        if self.probabilistic:
            self.concentration_head = nn.Conv2d(hidden_dim, 1, kernel_size=1)
            nn.init.zeros_(self.concentration_head.weight)
            initial_kappa = max(float(initial_kappa), 1e-3)
            initial_raw = torch.log(torch.expm1(torch.tensor(initial_kappa))).item()
            nn.init.constant_(self.concentration_head.bias, initial_raw)

    def forward(self, x):
        if not self.probabilistic:
            return torch.softmax(self.net(x), dim=1)
        features = self.net[:-1](x)
        abundance_logits = self.net[-1](features)
        concentration_raw = self.concentration_head(features)
        return abundance_logits, concentration_raw


class HapkeForwardModel(nn.Module):
    def __init__(
        self,
        num_endmembers,
        num_bands,
        mu0=0.5,
        mu=0.5,
        initial_endmembers=None,
        reference_reflectance=None,
        radiometric_scale=1.0,
    ):
        super().__init__()
        expected_shape = (int(num_endmembers), int(num_bands))
        if initial_endmembers is None:
            initial_logits = torch.randn(expected_shape) * 0.02
        else:
            initial_endmembers = torch.as_tensor(initial_endmembers, dtype=torch.float32)
            if tuple(initial_endmembers.shape) != expected_shape:
                raise ValueError(
                    f"Expected initial endmembers with shape {expected_shape}, "
                    f"got {tuple(initial_endmembers.shape)}"
                )
            initial_logits = torch.logit(initial_endmembers.clamp(1e-5, 1.0 - 1e-5))

        if reference_reflectance is None:
            reference_reflectance = torch.zeros(expected_shape, dtype=torch.float32)
        else:
            reference_reflectance = torch.as_tensor(reference_reflectance, dtype=torch.float32)
            if tuple(reference_reflectance.shape) != expected_shape:
                raise ValueError(
                    f"Expected reference reflectance with shape {expected_shape}, "
                    f"got {tuple(reference_reflectance.shape)}"
                )

        self.endmember_logits = nn.Parameter(initial_logits)
        self.register_buffer("mu0", torch.tensor(float(mu0)))
        self.register_buffer("mu", torch.tensor(float(mu)))
        self.register_buffer("radiometric_scale", torch.tensor(float(radiometric_scale)))
        self.register_buffer("reference_reflectance", reference_reflectance.clone())

    def _hapke_reflectance(self, w):
        return hapke_reflectance(w, mu0=self.mu0, mu=self.mu)

    def endmembers(self):
        return torch.sigmoid(self.endmember_logits)

    def endmember_reflectance(self, endmembers=None):
        if endmembers is None:
            endmembers = self.endmembers()
        return self.radiometric_scale * self._hapke_reflectance(endmembers)

    def forward(self, abundance_map):
        endmembers = self.endmembers()
        single_scattering = torch.einsum("nmhw,mb->nbhw", abundance_map, endmembers)
        w = single_scattering.clamp(1e-5, 1.0 - 1e-5)
        reflectance = self.radiometric_scale * self._hapke_reflectance(w)
        return reflectance, endmembers


class HapkeUnmixingBranch(nn.Module):
    def __init__(
        self,
        num_bands,
        num_endmembers,
        hidden_dim=64,
        mu0=0.5,
        mu=0.5,
        initial_endmembers=None,
        reference_reflectance=None,
        radiometric_scale=1.0,
        probabilistic_cfg=None,
    ):
        super().__init__()
        probabilistic_cfg = probabilistic_cfg or {}
        self.probabilistic = bool(probabilistic_cfg.get("enabled", False))
        kappa_target = float(probabilistic_cfg.get("kappa_target", 10.0))
        initial_kappa = float(
            probabilistic_cfg.get("initial_kappa", kappa_target)
        )
        self.abundance_estimator = AbundanceEstimator(
            num_bands,
            num_endmembers,
            hidden_dim,
            probabilistic=self.probabilistic,
            initial_kappa=initial_kappa,
        )
        if self.probabilistic:
            self.probabilistic_head = ProbabilisticAbundanceHead(
                kappa_min=float(probabilistic_cfg.get("kappa_min", 1e-3)),
                kappa_max=float(probabilistic_cfg.get("kappa_max", 1e3)),
                alpha_eps=float(probabilistic_cfg.get("alpha_eps", 1e-6)),
                reliability_reference=kappa_target,
            )
        self.forward_model = HapkeForwardModel(
            num_endmembers,
            num_bands,
            mu0=mu0,
            mu=mu,
            initial_endmembers=initial_endmembers,
            reference_reflectance=reference_reflectance,
            radiometric_scale=radiometric_scale,
        )

    def forward(self, x):
        abundance_output = self.abundance_estimator(x)
        posterior = {}
        if self.probabilistic:
            abundance_logits, concentration_raw = abundance_output
            posterior = self.probabilistic_head(
                abundance_logits,
                concentration_raw,
                sample=self.training,
            )
            abundance_map = posterior["mu"]
        else:
            abundance_map = abundance_output

        # Reconstruct from the posterior mean. A sampled abundance would make
        # reconstruction loss favor ever-larger kappa merely to suppress noise.
        x_hat, endmembers = self.forward_model(abundance_map)
        output = {
            "a_map": abundance_map,
            "x_hat": x_hat,
            "endmembers": endmembers,
            "endmember_reflectance": self.forward_model.endmember_reflectance(endmembers),
            "reference_reflectance": self.forward_model.reference_reflectance,
        }
        if self.probabilistic:
            output["x_hat_mean"] = x_hat
        output.update(posterior)
        return output
