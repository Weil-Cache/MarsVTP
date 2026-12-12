import torch
import torch.nn.functional as F


def spectral_angle_mapper(x_hat, x, eps=1e-6):
    pred = x_hat.permute(0, 2, 3, 1).reshape(-1, x_hat.shape[1])
    target = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
    pred = F.normalize(pred, dim=-1)
    target = F.normalize(target, dim=-1)
    cos = (pred * target).sum(dim=-1).clamp(-1.0 + eps, 1.0 - eps)
    return torch.acos(cos).mean()


def endmember_library_anchor_loss(endmember_reflectance, reference_reflectance):
    """Anchor learned endmember shapes to the library with stable cosine distance."""
    predicted = F.normalize(endmember_reflectance, dim=-1)
    reference = F.normalize(reference_reflectance, dim=-1)
    cosine_similarity = (predicted * reference).sum(dim=-1).clamp(-1.0, 1.0)
    return (1.0 - cosine_similarity).mean()


def hapke_loss(
    x_hat,
    x,
    endmember_reflectance=None,
    reference_reflectance=None,
    lambda_recon=1.0,
    lambda_sam=0.1,
    lambda_anchor=0.1,
):
    recon = F.mse_loss(x_hat, x)
    sam = spectral_angle_mapper(x_hat, x)
    if lambda_anchor == 0 or endmember_reflectance is None or reference_reflectance is None:
        anchor = x_hat.new_zeros(())
    else:
        anchor = endmember_library_anchor_loss(
            endmember_reflectance,
            reference_reflectance,
        )
    total = (
        lambda_recon * recon
        + lambda_sam * sam
        + lambda_anchor * anchor
    )
    return {
        "loss_hapke": total,
        "loss_recon": recon,
        "loss_sam": sam,
        "loss_anchor": anchor,
    }
