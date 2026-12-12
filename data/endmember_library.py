from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

from models.hapke_physics import (
    hapke_inverse_reflectance,
    hapke_reflectance,
)


@dataclass(frozen=True)
class EndmemberInitialization:
    labels: tuple
    roles: tuple
    wavelengths_um: np.ndarray
    reflectance: np.ndarray
    single_scattering_albedo: np.ndarray
    radiometric_scale: float
    mu0: float
    mu: float


def _load_wavelength_vector(path, unit, expected_bands):
    wavelength_path = Path(path)
    if not wavelength_path.is_file():
        raise FileNotFoundError(
            f"Dataset wavelength file not found: {wavelength_path}. "
            "Generate the configured interpolated MICA wavelength vector before training."
        )

    suffix = wavelength_path.suffix.lower()
    if suffix == ".npy":
        values = np.load(wavelength_path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(wavelength_path, allow_pickle=False) as archive:
            if len(archive.files) != 1:
                raise ValueError(f"Expected one wavelength array in {wavelength_path}, got {archive.files}")
            values = archive[archive.files[0]]
    elif suffix == ".mat":
        arrays = [
            np.asarray(value)
            for key, value in sio.loadmat(wavelength_path).items()
            if not key.startswith("__") and isinstance(value, np.ndarray)
        ]
        candidates = [value for value in arrays if value.size == int(expected_bands)]
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one {expected_bands}-element wavelength array in {wavelength_path}, "
                f"found {len(candidates)}"
            )
        values = candidates[0]
    else:
        try:
            values = np.loadtxt(wavelength_path, delimiter=",")
        except ValueError:
            values = np.loadtxt(wavelength_path)

    wavelengths = np.asarray(values, dtype=np.float64).reshape(-1)
    if wavelengths.size != int(expected_bands):
        raise ValueError(
            f"Wavelength count {wavelengths.size} does not match dataset band count {expected_bands}: "
            f"{wavelength_path}"
        )
    if not np.all(np.isfinite(wavelengths)):
        raise ValueError(f"Wavelength vector contains NaN or Inf: {wavelength_path}")

    normalized_unit = str(unit).strip().lower()
    if normalized_unit in {"nm", "nanometer", "nanometers"}:
        wavelengths = wavelengths / 1000.0
    elif normalized_unit not in {"um", "micrometer", "micrometers", "micron", "microns"}:
        raise ValueError(f"Unsupported wavelength_unit '{unit}'; use 'um' or 'nm'")
    if np.any(np.diff(wavelengths) <= 0):
        raise ValueError(f"Wavelength vector must be strictly increasing: {wavelength_path}")
    return wavelengths


def _load_mica_corrected_numerator(path):
    table = np.genfromtxt(path, delimiter=",", dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != 7:
        raise ValueError(f"Expected a 7-column MICA TAB file, got shape {table.shape}: {path}")

    wavelengths = table[:, 0]
    reflectance = table[:, 3]
    valid = (
        np.isfinite(wavelengths)
        & np.isfinite(reflectance)
        & (reflectance != 65535.0)
        & (reflectance >= 0.0)
    )
    wavelengths = wavelengths[valid]
    reflectance = reflectance[valid]
    if wavelengths.size < 2:
        raise ValueError(f"Too few valid corrected-numerator samples in {path}")

    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    reflectance = reflectance[order]
    unique_wavelengths, unique_indices = np.unique(wavelengths, return_index=True)
    return unique_wavelengths, reflectance[unique_indices]


def _validate_endmember_entries(cfg, entries):
    expected_count = int(cfg["model"]["num_endmembers"])
    if len(entries) != expected_count:
        raise ValueError(
            f"Configured {len(entries)} library endmembers but model.num_endmembers={expected_count}"
        )
    for entry in entries:
        missing = {"label", "spectrum", "role"} - set(entry)
        if missing:
            raise KeyError(f"Endmember entry is missing fields {sorted(missing)}: {entry}")
        if entry["role"] not in {"target", "interference"}:
            raise ValueError(f"Endmember role must be 'target' or 'interference': {entry}")

    class_labels = cfg["dataset"]["class_labels"]
    class_names = list(class_labels) if isinstance(class_labels, dict) else list(class_labels)
    target_labels = [entry["label"] for entry in entries if entry["role"] == "target"]
    if target_labels != class_names:
        raise ValueError(
            "Target endmembers must appear first in dataset class order. "
            f"Expected {class_names}, got {target_labels}"
        )


def load_endmember_initialization(cfg, hsi):
    library_cfg = cfg.get("endmember_library")
    if library_cfg is None:
        raise KeyError("endmember_library configuration is required for physical endmember initialization")

    entries = list(library_cfg["endmembers"])
    _validate_endmember_entries(cfg, entries)
    expected_bands = int(np.asarray(hsi).shape[-1])
    wavelengths = _load_wavelength_vector(
        library_cfg["wavelength_path"],
        library_cfg.get("wavelength_unit", "um"),
        expected_bands,
    )
    root = Path(library_cfg["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"MICA library directory not found: {root}")

    aligned_spectra = []
    for entry in entries:
        table_path = root / f"crism_typespec_{entry['spectrum']}.tab"
        if not table_path.is_file():
            raise FileNotFoundError(f"MICA spectrum not found: {table_path}")
        source_wavelengths, source_reflectance = _load_mica_corrected_numerator(table_path)
        if wavelengths[0] < source_wavelengths[0] or wavelengths[-1] > source_wavelengths[-1]:
            raise ValueError(
                f"Dataset wavelengths [{wavelengths[0]:.6f}, {wavelengths[-1]:.6f}] um exceed "
                f"the valid MICA range [{source_wavelengths[0]:.6f}, {source_wavelengths[-1]:.6f}] um "
                f"for {entry['spectrum']}; extrapolation is disabled"
            )
        aligned_spectra.append(np.interp(wavelengths, source_wavelengths, source_reflectance))

    reference_reflectance = np.stack(aligned_spectra, axis=0)
    mu0 = float(library_cfg.get("mu0", 0.5))
    mu = float(library_cfg.get("mu", 0.5))
    inverse_margin = float(library_cfg.get("inverse_margin", 1e-4))
    if not 0.0 < inverse_margin < 1.0:
        raise ValueError("endmember_library.inverse_margin must be in (0, 1)")

    safe_limit = float(
        hapke_reflectance(
            torch.tensor(1.0 - inverse_margin, dtype=torch.float64),
            mu0=mu0,
            mu=mu,
        ).item()
    )
    finite_hsi = np.asarray(hsi, dtype=np.float64)
    finite_hsi = finite_hsi[np.isfinite(finite_hsi)]
    if finite_hsi.size == 0:
        raise ValueError("HSI cube has no finite reflectance values")
    max_signal = max(float(finite_hsi.max()), float(reference_reflectance.max()))
    radiometric_scale = max(1.0, max_signal / safe_limit)

    ssa = hapke_inverse_reflectance(
        torch.from_numpy(reference_reflectance),
        mu0=mu0,
        mu=mu,
        radiometric_scale=radiometric_scale,
        eps=inverse_margin,
    ).numpy()
    return EndmemberInitialization(
        labels=tuple(str(entry["label"]) for entry in entries),
        roles=tuple(str(entry["role"]) for entry in entries),
        wavelengths_um=wavelengths.astype(np.float32),
        reflectance=reference_reflectance.astype(np.float32),
        single_scattering_albedo=ssa.astype(np.float32),
        radiometric_scale=float(radiometric_scale),
        mu0=mu0,
        mu=mu,
    )


def format_endmember_initialization(initialization):
    pairs = [
        f"{label}({role})"
        for label, role in zip(initialization.labels, initialization.roles)
    ]
    return (
        "Hapke endmember init | MICA corrected numerator I/F -> wavelength alignment -> SSA | "
        f"mu0={initialization.mu0:.4f} | mu={initialization.mu:.4f} | "
        f"radiometric_scale={initialization.radiometric_scale:.6f} | "
        f"wavelength={initialization.wavelengths_um[0]:.6f}-"
        f"{initialization.wavelengths_um[-1]:.6f} um | "
        f"endmembers: {', '.join(pairs)}"
    )
