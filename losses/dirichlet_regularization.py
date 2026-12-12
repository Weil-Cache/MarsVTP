import torch
import torch.nn.functional as F


def dirichlet_kl_to_symmetric_prior(alpha, prior_concentration=1.0):
    if alpha.ndim != 4:
        raise ValueError(f"Expected alpha shape N x M x H x W, got {tuple(alpha.shape)}")
    alpha_event_last = alpha.movedim(1, -1)
    prior = torch.full_like(alpha_event_last, float(prior_concentration))
    posterior_dist = torch.distributions.Dirichlet(alpha_event_last)
    prior_dist = torch.distributions.Dirichlet(prior)
    return torch.distributions.kl_divergence(posterior_dist, prior_dist).mean()


def log_concentration_regularization(kappa, target, eps=1e-8):
    target_tensor = kappa.new_tensor(float(target)).clamp_min(eps)
    return (torch.log(kappa.clamp_min(eps)) - torch.log(target_tensor)).square().mean()


def reconstruction_uncertainty_ranking_loss(kappa, x_hat_mean, x, eps=1e-6):
    """Rank concentration inversely to detached per-pixel spectral error."""
    if tuple(x_hat_mean.shape) != tuple(x.shape):
        raise ValueError(
            f"Expected matching reconstruction shapes, got {tuple(x_hat_mean.shape)} and {tuple(x.shape)}"
        )
    expected_kappa_shape = (x.shape[0], 1, x.shape[2], x.shape[3])
    if tuple(kappa.shape) != expected_kappa_shape:
        raise ValueError(f"Expected kappa shape {expected_kappa_shape}, got {tuple(kappa.shape)}")

    with torch.no_grad():
        predicted = F.normalize(x_hat_mean.detach(), dim=1)
        target = F.normalize(x.detach(), dim=1)
        cosine = (predicted * target).sum(dim=1, keepdim=True).clamp(
            -1.0 + eps,
            1.0 - eps,
        )
        spectral_error = torch.acos(cosine).reshape(-1)
        order = torch.argsort(spectral_error)

    pair_count = spectral_error.numel() // 2
    if pair_count == 0:
        zero = kappa.sum() * 0.0
        return zero, zero.detach(), spectral_error.mean()

    low_error_indices = order[:pair_count]
    high_error_indices = order[-pair_count:]
    error_gap = spectral_error[high_error_indices] - spectral_error[low_error_indices]
    valid_pairs = error_gap > eps
    log_kappa = torch.log(kappa.clamp_min(eps)).reshape(-1)
    ranking_logits = log_kappa[high_error_indices] - log_kappa[low_error_indices]
    valid_weights = valid_pairs.to(dtype=ranking_logits.dtype)
    valid_count = valid_weights.sum().clamp_min(1.0)
    loss = (F.softplus(ranking_logits) * valid_weights).sum() / valid_count
    pair_accuracy = (
        (ranking_logits < 0.0).to(valid_weights.dtype) * valid_weights
    ).sum() / valid_count
    return loss, pair_accuracy, spectral_error.mean()
