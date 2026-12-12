import torch
import torch.nn as nn
import torch.nn.functional as F

from .abundance_encoder import AbundanceFeatureEncoder
from .hapke_unmixing import HapkeUnmixingBranch
from .prototype_modules import PhysicalPrototypeProjector, PrototypeFusion, TextAbundanceFusion
from .text_branch import TextProjector
from .visual_encoder import HSIVisualEncoder


FIXED_FEATURE_FUSION_BETA = 0.5


class PhysicsSemanticPrototypeNet(nn.Module):
    def __init__(self, num_bands, num_classes, text_dim, cfg, endmember_initialization=None):
        super().__init__()
        model_cfg = cfg["model"]
        embedding_dim = int(model_cfg["embedding_dim"])
        num_endmembers = int(model_cfg["num_endmembers"])
        self.num_classes = int(num_classes)
        self.embedding_dim = embedding_dim
        self.num_endmembers = num_endmembers
        self.detach_abundance_for_classifier = bool(model_cfg.get("detach_abundance_for_classifier", True))
        probabilistic_enabled = bool(cfg.get("probabilistic_abundance", {}).get("enabled", False))
        self.tangent_abundance_fusion = bool(
            model_cfg.get(
                "tangent_abundance_fusion",
                model_cfg.get("uncertainty_aware_fusion", probabilistic_enabled),
            )
        )
        self.abundance_discriminability_temperature = float(
            model_cfg.get("abundance_discriminability_temperature", 0.07)
        )
        self.abundance_gate_strength = float(model_cfg.get("abundance_gate_strength", 0.5))
        if self.abundance_discriminability_temperature <= 0.0:
            raise ValueError("abundance_discriminability_temperature must be positive")
        if not 0.0 <= self.abundance_gate_strength <= 1.0:
            raise ValueError("abundance_gate_strength must be in [0, 1]")
        self._hapke_trainable = True

        self.visual_encoder = HSIVisualEncoder(
            num_bands=num_bands,
            embedding_dim=embedding_dim,
            hidden_dim=int(model_cfg.get("visual_hidden_dim", 64)),
            depth=int(model_cfg.get("swin_depth", 4)),
            num_heads=int(model_cfg.get("swin_num_heads", 4)),
            window_size=int(model_cfg.get("swin_window_size", 5)),
            mlp_ratio=float(model_cfg.get("swin_mlp_ratio", 4.0)),
            dropout=float(model_cfg.get("swin_dropout", 0.0)),
        )
        library_cfg = cfg.get("endmember_library", {})
        if endmember_initialization is None:
            initial_endmembers = None
            reference_reflectance = None
            radiometric_scale = 1.0
            mu0 = float(library_cfg.get("mu0", 0.5))
            mu = float(library_cfg.get("mu", 0.5))
        else:
            initial_endmembers = endmember_initialization.single_scattering_albedo
            reference_reflectance = endmember_initialization.reflectance
            radiometric_scale = endmember_initialization.radiometric_scale
            mu0 = endmember_initialization.mu0
            mu = endmember_initialization.mu

        self.hapke_branch = HapkeUnmixingBranch(
            num_bands=num_bands,
            num_endmembers=num_endmembers,
            hidden_dim=int(model_cfg.get("abundance_hidden_dim", 64)),
            mu0=mu0,
            mu=mu,
            initial_endmembers=initial_endmembers,
            reference_reflectance=reference_reflectance,
            radiometric_scale=radiometric_scale,
            probabilistic_cfg=cfg.get("probabilistic_abundance", {}),
        )
        self.abundance_encoder = AbundanceFeatureEncoder(num_endmembers, embedding_dim)
        self.text_projector = TextProjector(text_dim, embedding_dim)
        self.physical_projector = PhysicalPrototypeProjector(num_endmembers, embedding_dim)
        self.text_abundance_fusion = TextAbundanceFusion()
        self.prototype_fusion = PrototypeFusion()
        self.register_buffer("beta", torch.tensor(FIXED_FEATURE_FUSION_BETA))
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(model_cfg["temperature"]))))

    def reset_fixed_beta(self):
        self.beta.fill_(FIXED_FEATURE_FUSION_BETA)

    def set_hapke_trainable(self, trainable):
        self._hapke_trainable = bool(trainable)
        for param in self.hapke_branch.parameters():
            param.requires_grad_(self._hapke_trainable)
        if self._hapke_trainable:
            self.hapke_branch.train(self.training)
        else:
            self.hapke_branch.eval()

    def train(self, mode=True):
        super().train(mode)
        if not self._hapke_trainable:
            self.hapke_branch.eval()
        return self

    def compute_abundance_discriminability(self, z_a, class_abundance):
        """Measure whether abundance features prefer one class prototype."""
        if class_abundance is None:
            ones = torch.ones((z_a.shape[0], 1), dtype=z_a.dtype, device=z_a.device)
            return ones, None
        if (
            class_abundance.ndim != 2
            or class_abundance.shape[0] != self.num_classes
            or class_abundance.shape[1] != self.num_endmembers
        ):
            raise ValueError(
                "class_abundance must have shape "
                f"({self.num_classes}, {self.num_endmembers}), got {tuple(class_abundance.shape)}"
            )

        abundance_prototypes = self.abundance_encoder(class_abundance.detach())
        logits = z_a @ abundance_prototypes.t() / self.abundance_discriminability_temperature
        probabilities = F.softmax(logits, dim=-1)
        if self.num_classes <= 1:
            discriminability = torch.ones_like(probabilities[:, :1])
        else:
            entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(
                dim=-1,
                keepdim=True,
            )
            discriminability = 1.0 - entropy / torch.log(
                probabilities.new_tensor(float(self.num_classes))
            )
            discriminability = discriminability.clamp(0.0, 1.0)
        return discriminability, probabilities

    def encode_sample(self, x, class_abundance=None):
        z_v = self.visual_encoder(x)
        if self._hapke_trainable:
            hapke = self.hapke_branch(x)
        else:
            self.hapke_branch.eval()
            with torch.no_grad():
                hapke = self.hapke_branch(x)
        a_map = hapke["a_map"]
        center_h = a_map.shape[-2] // 2
        center_w = a_map.shape[-1] // 2
        a_center = a_map[:, :, center_h, center_w]
        a_for_cls = a_center.detach() if self.detach_abundance_for_classifier else a_center
        z_a = self.abundance_encoder(a_for_cls)
        abundance_discriminability, abundance_class_probabilities = (
            self.compute_abundance_discriminability(z_a, class_abundance)
        )
        gate_strength = self.abundance_gate_strength
        abundance_gate = (1.0 - gate_strength) + gate_strength * abundance_discriminability.detach()
        reliability_center = None
        mixedness_center = None
        z_v_unit = F.normalize(z_v, dim=-1)
        z_a_fusion = z_a
        if "reliability" in hapke:
            reliability_center = hapke["reliability"][:, :, center_h, center_w]
            mixedness_center = hapke["mixedness_entropy_normalized"][:, :, center_h, center_w]
        if self.tangent_abundance_fusion:
            parallel = (z_a * z_v_unit).sum(dim=-1, keepdim=True)
            z_a_fusion = z_a - parallel * z_v_unit
        effective_beta = self.beta * abundance_gate
        z = F.normalize(z_v_unit + effective_beta * z_a_fusion, dim=-1)
        output = {
            "z_v": z_v,
            "a_map": a_map,
            "a_center": a_center,
            "z_a": z_a,
            "z_a_fusion": z_a_fusion,
            "z": z,
            "abundance_discriminability": abundance_discriminability,
            "abundance_gate": abundance_gate,
            "effective_beta": effective_beta,
            "x_hat": hapke["x_hat"],
            "endmembers": hapke["endmembers"],
            "endmember_reflectance": hapke["endmember_reflectance"],
            "reference_reflectance": hapke["reference_reflectance"],
        }
        if reliability_center is not None:
            output["reliability_center"] = reliability_center
            output["mixedness_center"] = mixedness_center
        if abundance_class_probabilities is not None:
            output["abundance_class_probabilities"] = abundance_class_probabilities
        for key in (
            "kappa",
            "alpha",
            "uncertainty",
            "reliability",
            "posterior_variance",
            "mixedness_entropy",
            "mixedness_entropy_normalized",
            "x_hat_mean",
        ):
            if key in hapke:
                output[key] = hapke[key]
        return output

    def compose_prototypes(self, class_visual, class_abundance, text_embedding):
        p_v = F.normalize(class_visual.detach(), dim=-1)
        a_bar = class_abundance.detach()
        p_t = self.text_projector(text_embedding)
        p_a = self.physical_projector(a_bar)
        p_ta = self.text_abundance_fusion(p_t, p_a)
        p = self.prototype_fusion(p_v, p_ta)
        return {
            "P_v": p_v,
            "A_bar": a_bar,
            "P_t": p_t,
            "P_a": p_a,
            "P_ta": p_ta,
            "P": p,
        }

    def classify(self, z, prototypes):
        temperature = torch.exp(self.log_temperature).clamp_min(1e-4)
        return z @ prototypes.t() / temperature

    def forward_train(self, x, class_visual, class_abundance, text_embedding):
        sample = self.encode_sample(x, class_abundance=class_abundance)
        proto = self.compose_prototypes(class_visual, class_abundance, text_embedding)
        sample["logits"] = self.classify(sample["z"], proto["P"])
        sample["prototypes"] = proto
        return sample

    def forward_inference(self, x, frozen_prototype_bank, class_abundance=None):
        sample = self.encode_sample(x, class_abundance=class_abundance)
        logits = self.classify(sample["z"], F.normalize(frozen_prototype_bank, dim=-1))
        pred = torch.argmax(logits, dim=1)
        output = {
            "z_v": sample["z_v"],
            "z_a": sample["z_a"],
            "z_a_fusion": sample["z_a_fusion"],
            "z": sample["z"],
            "a_center": sample["a_center"],
            "abundance_discriminability": sample["abundance_discriminability"],
            "abundance_gate": sample["abundance_gate"],
            "effective_beta": sample["effective_beta"],
            "logits": logits,
            "pred": pred,
        }
        if "abundance_class_probabilities" in sample:
            output["abundance_class_probabilities"] = sample[
                "abundance_class_probabilities"
            ]
        return output
