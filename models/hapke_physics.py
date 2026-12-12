import torch


def _scalar_like(value, reference):
    return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)


def hapke_reflectance(single_scattering_albedo, mu0=0.5, mu=0.5):
    """Simplified isotropic Hapke forward model used by the unmixing branch."""
    w = torch.as_tensor(single_scattering_albedo)
    mu0_tensor = _scalar_like(mu0, w)
    mu_tensor = _scalar_like(mu, w)
    sqrt_term = torch.sqrt(torch.clamp(1.0 - w, min=0.0))
    h_mu0 = (1.0 + 2.0 * mu0_tensor) / (1.0 + 2.0 * mu0_tensor * sqrt_term)
    h_mu = (1.0 + 2.0 * mu_tensor) / (1.0 + 2.0 * mu_tensor * sqrt_term)
    return (
        w
        * mu0_tensor
        / (4.0 * (mu0_tensor + mu_tensor))
        * h_mu0
        * h_mu
    )


def hapke_reflectance_limit(mu0=0.5, mu=0.5, dtype=torch.float64):
    """Maximum reflectance of the simplified model, attained at SSA=1."""
    one = torch.ones((), dtype=dtype)
    return hapke_reflectance(one, mu0=mu0, mu=mu)


def hapke_inverse_reflectance(
    reflectance,
    mu0=0.5,
    mu=0.5,
    radiometric_scale=1.0,
    eps=1e-6,
):
    """Analytically invert the simplified Hapke model from reflectance to SSA."""
    r = torch.as_tensor(reflectance)
    if not r.is_floating_point():
        r = r.to(torch.float32)

    mu0_tensor = _scalar_like(mu0, r)
    mu_tensor = _scalar_like(mu, r)
    scale_tensor = _scalar_like(radiometric_scale, r)
    if bool((scale_tensor <= 0).item()):
        raise ValueError("radiometric_scale must be positive")

    normalized = r / scale_tensor
    limit = (
        mu0_tensor
        * (1.0 + 2.0 * mu0_tensor)
        * (1.0 + 2.0 * mu_tensor)
        / (4.0 * (mu0_tensor + mu_tensor))
    )
    tolerance = max(float(eps) * 10.0, 1e-7)
    invalid = (normalized < -tolerance) | (normalized > limit + tolerance)
    if bool(torch.any(invalid).item()):
        value_min = float(normalized.min().item())
        value_max = float(normalized.max().item())
        limit_value = float(limit.item())
        raise ValueError(
            "Reflectance is outside the invertible Hapke range after scaling: "
            f"min={value_min:.6g}, max={value_max:.6g}, allowed=[0, {limit_value:.6g}]"
        )

    normalized = normalized.clamp(min=0.0, max=float(limit.item()))
    k = limit
    q = normalized / k
    a = 1.0 + 4.0 * q * mu0_tensor * mu_tensor
    b = 2.0 * q * (mu0_tensor + mu_tensor)
    c = q - 1.0
    discriminant = torch.clamp(b.square() - 4.0 * a * c, min=0.0)
    sqrt_one_minus_w = (-b + torch.sqrt(discriminant)) / (2.0 * a)
    w = 1.0 - sqrt_one_minus_w.square()
    return w.clamp(min=float(eps), max=1.0 - float(eps))
