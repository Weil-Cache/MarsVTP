import torch
import torch.nn.functional as F


def abundance_to_visual_relation_distillation(
    visual_features,
    class_visual,
    abundance_class_probabilities,
    abundance_discriminability,
    temperature=0.07,
    eps=1e-8,
):
    """Transfer only discriminative abundance class relations to the visual branch."""
    if visual_features.ndim != 2:
        raise ValueError(f"Expected visual_features N x D, got {tuple(visual_features.shape)}")
    if class_visual.ndim != 2 or class_visual.shape[1] != visual_features.shape[1]:
        raise ValueError(
            "class_visual must be C x D and match visual_features, got "
            f"{tuple(class_visual.shape)}"
        )
    expected_prob_shape = (visual_features.shape[0], class_visual.shape[0])
    if tuple(abundance_class_probabilities.shape) != expected_prob_shape:
        raise ValueError(
            f"Expected abundance_class_probabilities {expected_prob_shape}, got "
            f"{tuple(abundance_class_probabilities.shape)}"
        )
    if tuple(abundance_discriminability.shape) not in {
        (visual_features.shape[0],),
        (visual_features.shape[0], 1),
    }:
        raise ValueError(
            "abundance_discriminability must be N or N x 1, got "
            f"{tuple(abundance_discriminability.shape)}"
        )
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive")

    visual = F.normalize(visual_features, dim=-1)
    visual_prototypes = F.normalize(class_visual.detach(), dim=-1)
    visual_log_probabilities = F.log_softmax(
        visual @ visual_prototypes.t() / float(temperature),
        dim=-1,
    )

    teacher = abundance_class_probabilities.detach().clamp_min(eps)
    teacher = teacher / teacher.sum(dim=-1, keepdim=True)
    per_sample_kl = torch.sum(
        teacher * (teacher.log() - visual_log_probabilities),
        dim=-1,
    )
    weights = abundance_discriminability.detach().reshape(-1).clamp(0.0, 1.0)
    weighted_kl = (weights * per_sample_kl).mean()

    return {
        "loss_relation_distill": weighted_kl,
        "relation_kl_unweighted": per_sample_kl.mean(),
        "relation_weight_mean": weights.mean(),
    }
