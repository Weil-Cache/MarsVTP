import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.datasets import create_datasets
from data.endmember_library import (
    format_endmember_initialization,
    load_endmember_initialization,
)
from losses import (
    abundance_to_visual_relation_distillation,
    dirichlet_kl_to_symmetric_prior,
    hapke_loss,
    log_concentration_regularization,
    prototype_alignment_loss,
    reconstruction_uncertainty_ranking_loss,
)
from models import PhysicsSemanticPrototypeNet
from models.text_branch import build_frozen_text_embeddings
from result_utils import (
    append_log,
    compute_sample_metrics,
    prepare_result_dirs,
    restore_prediction_map,
    save_classification_visualization,
    save_endmember_library_ssa_visualization,
    save_abundance_uncertainty_visualization,
    save_hapke_full_unmixing_visualization,
    save_stage_b_diagnostics_visualization,
    save_metrics_txt,
    save_model_checkpoint,
    save_prototype_checkpoint,
    spearman_correlation,
)
from training.prototypes import PrototypeMemory, compute_class_statistics
from utils import (
    AverageMeter,
    fixed_seed,
    format_dataset_hyperparameter_summary,
    format_model_parameter_summary,
    load_config,
    save_json,
)


def make_loader(dataset, cfg, shuffle):
    return DataLoader(
        dataset,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=shuffle,
        num_workers=int(cfg["dataset"].get("num_workers", 0)),
        pin_memory=bool(cfg["dataset"].get("pin_memory", True)),
    )


class WholeImagePatchDataset(Dataset):
    def __init__(self, hsi, patch_size, crop_box=None):
        self.hsi = np.asarray(hsi, dtype=np.float32)
        self.patch_size = int(patch_size)
        self.pad = self.patch_size // 2
        self.height, self.width = self.hsi.shape[:2]
        if crop_box is None:
            self.row_start, self.row_end, self.col_start, self.col_end = 0, self.height, 0, self.width
        else:
            self.row_start, self.row_end, self.col_start, self.col_end = [int(value) for value in crop_box]
        self.crop_height = self.row_end - self.row_start
        self.crop_width = self.col_end - self.col_start
        self.padded_hsi = np.pad(self.hsi, ((self.pad, self.pad), (self.pad, self.pad), (0, 0)), mode="symmetric")

    def __len__(self):
        return self.crop_height * self.crop_width

    def __getitem__(self, index):
        row = self.row_start + int(index) // self.crop_width
        col = self.col_start + int(index) % self.crop_width
        patch = self.padded_hsi[row:row + self.patch_size, col:col + self.patch_size]
        patch = np.asarray(np.copy(patch).transpose(2, 0, 1), dtype=np.float32)
        return {
            "x": torch.from_numpy(patch),
            "row": torch.tensor(row, dtype=torch.long),
            "col": torch.tensor(col, dtype=torch.long),
        }


def _build_strided_positions(length, stride):
    positions = list(range(0, int(length), int(stride)))
    last = int(length) - 1
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


class StridedWholeImagePatchDataset(Dataset):
    def __init__(self, hsi, patch_size, stride):
        self.hsi = np.asarray(hsi, dtype=np.float32)
        self.patch_size = int(patch_size)
        self.stride = max(1, int(stride))
        self.pad = self.patch_size // 2
        self.height, self.width = self.hsi.shape[:2]
        self.rows = _build_strided_positions(self.height, self.stride)
        self.cols = _build_strided_positions(self.width, self.stride)
        self.padded_hsi = np.pad(self.hsi, ((self.pad, self.pad), (self.pad, self.pad), (0, 0)), mode="symmetric")

    def __len__(self):
        return len(self.rows) * len(self.cols)

    def __getitem__(self, index):
        row = self.rows[int(index) // len(self.cols)]
        col = self.cols[int(index) % len(self.cols)]
        patch = self.padded_hsi[row:row + self.patch_size, col:col + self.patch_size]
        patch = np.asarray(np.copy(patch).transpose(2, 0, 1), dtype=np.float32)
        return {
            "x": torch.from_numpy(patch),
            "row": torch.tensor(row, dtype=torch.long),
            "col": torch.tensor(col, dtype=torch.long),
        }


def make_hapke_loader(hsi, cfg):
    patch_size = int(cfg["dataset"]["patch_size"])
    stride = max(1, patch_size // 2)
    dataset = StridedWholeImagePatchDataset(hsi, patch_size=patch_size, stride=stride)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["dataset"].get("num_workers", 0)),
        pin_memory=bool(cfg["dataset"].get("pin_memory", True)),
    )
    return loader, dataset


def _hapke_loss_kwargs(cfg):
    loss_cfg = cfg.get("loss", {})
    return {
        "lambda_recon": float(loss_cfg.get("lambda_recon", 1.0)),
        "lambda_sam": float(loss_cfg.get("lambda_sam", 0.1)),
        "lambda_anchor": float(loss_cfg.get("lambda_endmember_anchor", 0.1)),
    }


def _hapke_loss_from_output(out, x, loss_kwargs, cfg=None, epoch=None):
    losses = hapke_loss(
        out["x_hat"],
        x,
        endmember_reflectance=out["endmember_reflectance"],
        reference_reflectance=out["reference_reflectance"],
        **loss_kwargs,
    )
    if "alpha" not in out:
        return losses

    probabilistic_cfg = (cfg or {}).get("probabilistic_abundance", {})
    kl_weight = float(probabilistic_cfg.get("kl_weight", 1e-4))
    warmup_epochs = max(0, int(probabilistic_cfg.get("kl_warmup_epochs", 0)))
    if epoch is None or warmup_epochs == 0:
        beta_kl = kl_weight
    else:
        beta_kl = kl_weight * min(1.0, float(epoch) / float(warmup_epochs))
    kappa_weight = float(probabilistic_cfg.get("kappa_reg_weight", 0.0))
    kappa_target = float(probabilistic_cfg.get("kappa_target", 10.0))
    uncertainty_rank_weight = float(probabilistic_cfg.get("uncertainty_rank_weight", 0.0))
    prior_concentration = float(probabilistic_cfg.get("prior_concentration", 1.0))

    loss_kl = dirichlet_kl_to_symmetric_prior(out["alpha"], prior_concentration)
    loss_kappa = log_concentration_regularization(out["kappa"], kappa_target)
    loss_uncertainty_rank, uncertainty_pair_accuracy, spectral_error_mean = (
        reconstruction_uncertainty_ranking_loss(
            out["kappa"],
            out.get("x_hat_mean", out["x_hat"]),
            x,
        )
    )
    losses["loss_hapke_base"] = losses["loss_hapke"]
    losses["loss_kl"] = loss_kl
    losses["loss_kappa"] = loss_kappa
    losses["loss_uncertainty_rank"] = loss_uncertainty_rank
    losses["uncertainty_pair_accuracy"] = uncertainty_pair_accuracy
    losses["spectral_error_mean"] = spectral_error_mean
    losses["beta_kl"] = out["alpha"].new_tensor(beta_kl)
    losses["uncertainty_rank_weight"] = out["alpha"].new_tensor(uncertainty_rank_weight)
    losses["loss_hapke"] = (
        losses["loss_hapke"]
        + beta_kl * loss_kl
        + kappa_weight * loss_kappa
        + uncertainty_rank_weight * loss_uncertainty_rank
    )
    return losses


def _uncertainty_metric_values(out):
    if "kappa" not in out:
        return {}
    return {
        "kappa_mean": out["kappa"].mean(),
        "kappa_std": out["kappa"].std(unbiased=False),
        "uncertainty_mean": out["uncertainty"].mean(),
        "uncertainty_std": out["uncertainty"].std(unbiased=False),
        "reliability_mean": out["reliability"].mean(),
        "posterior_variance_mean": out["posterior_variance"].mean(),
        "mixedness_mean": out["mixedness_entropy_normalized"].mean(),
    }


def format_stage_a_uncertainty_metrics(epoch, metrics):
    if "kappa_mean" not in metrics:
        return None
    return (
        f"Stage A epoch {epoch:03d} uncertainty | "
        f"loss_kl {metrics['loss_kl']:.6f} | beta_kl {metrics['beta_kl']:.6f} | "
        f"loss_kappa {metrics['loss_kappa']:.6f} | "
        f"loss_u_rank {metrics['loss_uncertainty_rank']:.6f} | "
        f"u_pair_acc {metrics['uncertainty_pair_accuracy']:.4f} | "
        f"spectral_error {metrics['spectral_error_mean']:.6f} | "
        f"abundance_kappa {metrics['kappa_mean']:.6f}+/-{metrics['kappa_std']:.6f} | "
        f"uncertainty {metrics['uncertainty_mean']:.6f}+/-{metrics['uncertainty_std']:.6f} | "
        f"reliability {metrics['reliability_mean']:.6f} | "
        f"posterior_variance {metrics['posterior_variance_mean']:.6f} | "
        f"normalized_mixedness {metrics['mixedness_mean']:.6f}"
    )


def train_hapke_epoch(model, loader, optimizer, cfg, device, epoch):
    model.train()
    meters = {
        "loss_hapke": AverageMeter(),
        "loss_recon": AverageMeter(),
        "loss_sam": AverageMeter(),
        "loss_anchor": AverageMeter(),
    }
    if model.hapke_branch.probabilistic:
        for name in (
            "loss_hapke_base",
            "loss_kl",
            "loss_kappa",
            "loss_uncertainty_rank",
            "uncertainty_pair_accuracy",
            "spectral_error_mean",
            "beta_kl",
            "uncertainty_rank_weight",
            "kappa_mean",
            "kappa_std",
            "uncertainty_mean",
            "uncertainty_std",
            "reliability_mean",
            "posterior_variance_mean",
            "mixedness_mean",
        ):
            meters[name] = AverageMeter()
    loss_kwargs = _hapke_loss_kwargs(cfg)
    for batch in loader:
        x = batch["x"].to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model.hapke_branch(x)
        losses = _hapke_loss_from_output(out, x, loss_kwargs, cfg=cfg, epoch=epoch)
        losses["loss_hapke"].backward()
        optimizer.step()
        values = {**losses, **_uncertainty_metric_values(out)}
        for name, meter in meters.items():
            meter.update(values[name].item(), x.shape[0])
    return {name: meter.avg for name, meter in meters.items()}


def train_classifier_epoch(model, train_loader, prototype_memory, optimizer, text_embedding, cfg, device, epoch, include_hapke):
    model.train()
    loss_meter = AverageMeter()
    cls_meter = AverageMeter()
    align_meter = AverageMeter()
    hapke_meter = AverageMeter()
    anchor_meter = AverageMeter()
    gate_meter = AverageMeter()
    gate_std_meter = AverageMeter()
    fusion_cosine_meter = AverageMeter()
    tangent_cosine_meter = AverageMeter()
    relation_distill_meter = AverageMeter()
    relation_kl_unweighted_meter = AverageMeter()
    relation_weight_meter = AverageMeter()
    classification_margin_meter = AverageMeter()
    lambda_hapke = float(cfg["loss"]["lambda_hapke"]) if include_hapke else 0.0
    lambda_align = float(cfg["loss"]["lambda_align"])
    lambda_relation_distill = float(cfg["loss"].get("lambda_relation_distill", 0.0))
    loss_kwargs = _hapke_loss_kwargs(cfg) if include_hapke else None
    align_temp = float(cfg["model"]["alignment_temperature"])

    for batch in train_loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        class_visual, class_abundance = prototype_memory.update_from_batch(model, x, y)
        optimizer.zero_grad(set_to_none=True)
        out = model.forward_train(x, class_visual, class_abundance, text_embedding)
        loss_cls = F.cross_entropy(out["logits"], y)
        loss_align = prototype_alignment_loss(
            out["prototypes"]["P_v"],
            out["prototypes"]["P_ta"],
            align_temp,
        )
        relation_parts = abundance_to_visual_relation_distillation(
            out["z_v"],
            class_visual,
            out["abundance_class_probabilities"],
            out["abundance_discriminability"],
            temperature=align_temp,
        )
        if include_hapke:
            hapke_parts = _hapke_loss_from_output(out, x, loss_kwargs, cfg=cfg)
            loss_hapke = hapke_parts["loss_hapke"]
            loss_anchor = hapke_parts["loss_anchor"]
        else:
            loss_hapke = out["z"].new_zeros(())
            loss_anchor = out["z"].new_zeros(())
        loss = (
            loss_cls
            + lambda_align * loss_align
            + lambda_relation_distill * relation_parts["loss_relation_distill"]
            + lambda_hapke * loss_hapke
        )
        loss.backward()
        optimizer.step()

        n = x.shape[0]
        loss_meter.update(loss.item(), n)
        cls_meter.update(loss_cls.item(), n)
        align_meter.update(loss_align.item(), n)
        hapke_meter.update(loss_hapke.item(), n)
        anchor_meter.update(loss_anchor.item(), n)
        gate_meter.update(out["abundance_gate"].mean().item(), n)
        gate_std_meter.update(out["abundance_gate"].std(unbiased=False).item(), n)
        fusion_cosine_meter.update(F.cosine_similarity(out["z_v"], out["z_a"], dim=-1).mean().item(), n)
        tangent_cosine_meter.update(
            F.cosine_similarity(out["z_v"], out["z_a_fusion"], dim=-1).mean().item(),
            n,
        )
        relation_distill_meter.update(relation_parts["loss_relation_distill"].item(), n)
        relation_kl_unweighted_meter.update(relation_parts["relation_kl_unweighted"].item(), n)
        relation_weight_meter.update(relation_parts["relation_weight_mean"].item(), n)
        with torch.no_grad():
            cosine_logits = out["logits"] * model.log_temperature.exp().clamp_min(1e-4)
            true_similarity = cosine_logits.gather(1, y[:, None]).squeeze(1)
            negative_similarity = cosine_logits.masked_fill(
                F.one_hot(y, num_classes=cosine_logits.shape[1]).bool(),
                float("-inf"),
            ).max(dim=1).values
            classification_margin_meter.update(
                (true_similarity - negative_similarity).mean().item(),
                n,
            )
    return class_visual, class_abundance, {
        "loss": loss_meter.avg,
        "loss_cls": cls_meter.avg,
        "loss_align": align_meter.avg,
        "loss_hapke": hapke_meter.avg,
        "loss_anchor": anchor_meter.avg,
        "abundance_gate_mean": gate_meter.avg,
        "abundance_gate_std": gate_std_meter.avg,
        "effective_beta_mean": float(model.beta.detach().item()) * gate_meter.avg,
        "cos_zv_za_mean": fusion_cosine_meter.avg,
        "cos_zv_za_fusion_mean": tangent_cosine_meter.avg,
        "loss_relation_distill": relation_distill_meter.avg,
        "relation_kl_unweighted": relation_kl_unweighted_meter.avg,
        "relation_weight_mean": relation_weight_meter.avg,
        "classification_cosine_margin": classification_margin_meter.avg,
    }


@torch.no_grad()
def evaluate(
    model,
    loader,
    frozen_prototype_bank,
    device,
    collect_classification_margin=False,
    class_abundance=None,
    collect_stage_b_diagnostics=False,
    class_visual=None,
):
    if collect_stage_b_diagnostics and (class_abundance is None or class_visual is None):
        raise ValueError(
            "Stage B diagnostics require both class_abundance and class_visual"
        )
    model.eval()
    pred, target, coords = [], [], []
    classification_margins = []
    stage_b_values = {
        key: []
        for key in (
            "abundance_discriminability",
            "abundance_teacher_margin",
            "abundance_teacher_correct",
            "visual_relation_correct",
            "teacher_visual_agreement",
            "relation_kl",
            "abundance_gate",
            "effective_beta",
        )
    }
    index = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        out = model.forward_inference(
            x,
            frozen_prototype_bank,
            class_abundance=class_abundance,
        )
        pred.extend(out["pred"].detach().cpu().numpy().tolist())
        target.extend(y.detach().cpu().numpy().tolist())
        if collect_classification_margin:
            top_two = out["logits"].topk(k=2, dim=1).values
            cosine_margin = (
                (top_two[:, 0] - top_two[:, 1])
                * model.log_temperature.exp().clamp_min(1e-4)
            )
            classification_margins.extend(cosine_margin.cpu().numpy().tolist())
        if collect_stage_b_diagnostics:
            abundance_probabilities = out["abundance_class_probabilities"]
            abundance_top_two = abundance_probabilities.topk(k=2, dim=1).values
            abundance_prediction = abundance_probabilities.argmax(dim=1)
            visual_logits = (
                F.normalize(out["z_v"], dim=-1)
                @ F.normalize(class_visual, dim=-1).t()
                / model.abundance_discriminability_temperature
            )
            visual_probabilities = F.softmax(visual_logits, dim=-1)
            visual_prediction = visual_probabilities.argmax(dim=1)
            teacher = abundance_probabilities.detach().clamp_min(1e-8)
            teacher = teacher / teacher.sum(dim=-1, keepdim=True)
            relation_kl = torch.sum(
                teacher * (teacher.log() - visual_probabilities.clamp_min(1e-8).log()),
                dim=-1,
            )
            batch_diagnostics = {
                "abundance_discriminability": out["abundance_discriminability"].reshape(-1),
                "abundance_teacher_margin": abundance_top_two[:, 0] - abundance_top_two[:, 1],
                "abundance_teacher_correct": abundance_prediction.eq(y).float(),
                "visual_relation_correct": visual_prediction.eq(y).float(),
                "teacher_visual_agreement": abundance_prediction.eq(visual_prediction).float(),
                "relation_kl": relation_kl,
                "abundance_gate": out["abundance_gate"].reshape(-1),
                "effective_beta": out["effective_beta"].reshape(-1),
            }
            for key, values in batch_diagnostics.items():
                stage_b_values[key].extend(values.detach().cpu().numpy().tolist())
        batch_size = x.shape[0]
        coords.extend(loader.dataset.indices[index:index + batch_size].tolist())
        index += batch_size
    result = (np.array(pred), np.array(target), np.array(coords))
    extras = []
    if collect_classification_margin:
        extras.append(np.asarray(classification_margins, dtype=np.float32))
    if collect_stage_b_diagnostics:
        extras.append(
            {
                key: np.asarray(values, dtype=np.float32)
                for key, values in stage_b_values.items()
            }
        )
    return (*result, *extras)


def summarize_stage_b_diagnostics(diagnostics, classification_margin):
    discriminability = np.asarray(
        diagnostics["abundance_discriminability"],
        dtype=np.float32,
    )
    relation_kl = np.asarray(diagnostics["relation_kl"], dtype=np.float32)
    summary = {
        "abundance_discriminability_mean": float(discriminability.mean()),
        "abundance_discriminability_std": float(discriminability.std()),
        "abundance_discriminability_p02": float(np.percentile(discriminability, 2)),
        "abundance_discriminability_median": float(np.median(discriminability)),
        "abundance_discriminability_p98": float(np.percentile(discriminability, 98)),
        "abundance_teacher_margin_mean": float(
            np.mean(diagnostics["abundance_teacher_margin"])
        ),
        "abundance_teacher_accuracy": float(
            100.0 * np.mean(diagnostics["abundance_teacher_correct"])
        ),
        "visual_relation_accuracy": float(
            100.0 * np.mean(diagnostics["visual_relation_correct"])
        ),
        "teacher_visual_agreement": float(
            100.0 * np.mean(diagnostics["teacher_visual_agreement"])
        ),
        "relation_kl_mean": float(relation_kl.mean()),
        "relation_weighted_kl_mean": float(
            np.mean(discriminability * relation_kl)
        ),
        "abundance_gate_mean": float(np.mean(diagnostics["abundance_gate"])),
        "abundance_gate_std": float(np.std(diagnostics["abundance_gate"])),
        "effective_beta_mean": float(np.mean(diagnostics["effective_beta"])),
        "classification_cosine_margin_mean": float(np.mean(classification_margin)),
    }
    correct = np.asarray(diagnostics["abundance_teacher_correct"], dtype=bool)
    summary["discriminability_correct_mean"] = (
        float(discriminability[correct].mean()) if np.any(correct) else float("nan")
    )
    summary["discriminability_incorrect_mean"] = (
        float(discriminability[~correct].mean()) if np.any(~correct) else float("nan")
    )
    return summary


def restore_scalar_map(values, coords, shape, padding):
    scalar_map = np.full(shape, np.nan, dtype=np.float32)
    if len(coords) == 0:
        return scalar_map
    rows = coords[:, 0].astype(int) - int(padding)
    cols = coords[:, 1].astype(int) - int(padding)
    valid = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    scalar_map[rows[valid], cols[valid]] = np.asarray(values, dtype=np.float32)[valid]
    return scalar_map


@torch.no_grad()
def build_prototype_bank_from_memory(model, prototype_memory, text_embedding):
    proto = model.compose_prototypes(
        prototype_memory.class_visual,
        prototype_memory.class_abundance,
        text_embedding,
    )
    return proto["P"].detach(), prototype_memory.class_visual.detach(), prototype_memory.class_abundance.detach()


def _global_ssim(original, reconstructed, data_range):
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    x = original.reshape(-1, original.shape[-1]).astype(np.float64)
    y = reconstructed.reshape(-1, reconstructed.shape[-1]).astype(np.float64)
    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    var_x = ((x - mu_x) ** 2).mean(axis=0)
    var_y = ((y - mu_y) ** 2).mean(axis=0)
    cov_xy = ((x - mu_x) * (y - mu_y)).mean(axis=0)
    value = ((2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2) + 1e-12
    )
    return float(np.mean(value))


def compute_reconstruction_metrics(original, reconstructed):
    original = np.asarray(original, dtype=np.float32)
    reconstructed = np.asarray(reconstructed, dtype=np.float32)
    mse = float(np.mean((original - reconstructed) ** 2))
    data_range = float(original.max() - original.min())
    if data_range <= 0.0:
        data_range = 1.0
    psnr = float("inf") if mse <= 0.0 else float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))

    try:
        from scipy.ndimage import uniform_filter
    except Exception:
        return {"PSNR": psnr, "SSIM": _global_ssim(original, reconstructed, data_range)}

    window = min(7, original.shape[0], original.shape[1])
    if window < 2:
        return {"PSNR": psnr, "SSIM": _global_ssim(original, reconstructed, data_range)}

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    values = []
    for band in range(original.shape[-1]):
        x = original[..., band].astype(np.float64)
        y = reconstructed[..., band].astype(np.float64)
        mu_x = uniform_filter(x, size=window, mode="reflect")
        mu_y = uniform_filter(y, size=window, mode="reflect")
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        var_x = np.maximum(uniform_filter(x * x, size=window, mode="reflect") - mu_x2, 0.0)
        var_y = np.maximum(uniform_filter(y * y, size=window, mode="reflect") - mu_y2, 0.0)
        cov_xy = uniform_filter(x * y, size=window, mode="reflect") - mu_xy
        ssim_map = ((2.0 * mu_xy + c1) * (2.0 * cov_xy + c2)) / (
            (mu_x2 + mu_y2 + c1) * (var_x + var_y + c2) + 1e-12
        )
        values.append(float(np.mean(ssim_map)))
    return {"PSNR": psnr, "SSIM": float(np.mean(values))}


def select_unmixing_crop(hsi_shape, gt, crop_size):
    height, width = hsi_shape[:2]
    crop_h = min(int(crop_size), height)
    crop_w = min(int(crop_size), width)
    if gt is not None and np.any(gt > 0):
        coords = np.argwhere(gt > 0)
        center_row = int(round((coords[:, 0].min() + coords[:, 0].max()) / 2.0))
        center_col = int(round((coords[:, 1].min() + coords[:, 1].max()) / 2.0))
    else:
        center_row = height // 2
        center_col = width // 2
    row_start = int(np.clip(center_row - crop_h // 2, 0, height - crop_h))
    col_start = int(np.clip(center_col - crop_w // 2, 0, width - crop_w))
    return row_start, row_start + crop_h, col_start, col_start + crop_w


@torch.no_grad()
def evaluate_stage_a_full_unmixing(model, hsi, gt, cfg, device, final_losses):
    model.eval()
    patch_size = int(cfg["dataset"]["patch_size"])
    crop_size = int(cfg.get("visualization", {}).get("unmixing_crop_size", 64))
    crop_box = select_unmixing_crop(hsi.shape, gt, crop_size)
    crop_r1, crop_r2, crop_c1, crop_c2 = crop_box
    dataset = WholeImagePatchDataset(hsi, patch_size, crop_box=crop_box)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"].get("num_workers", 0)),
        pin_memory=bool(cfg["dataset"].get("pin_memory", True)),
    )
    height, width, bands = hsi.shape
    crop_height = crop_r2 - crop_r1
    crop_width = crop_c2 - crop_c1
    reconstructed_sum = np.zeros((crop_height, crop_width, bands), dtype=np.float32)
    abundance_sum = np.zeros((model.num_endmembers, crop_height, crop_width), dtype=np.float32)
    diagnostic_sums = None
    weight = np.zeros((crop_height, crop_width), dtype=np.float32)
    endmembers_np = None
    pad = patch_size // 2
    progress = tqdm(loader, desc=f"Stage A {crop_height}x{crop_width} unmixing", dynamic_ncols=True, leave=False)
    for batch in progress:
        x = batch["x"].to(device)
        out = model.hapke_branch(x)
        rows = batch["row"].detach().cpu().numpy()
        cols = batch["col"].detach().cpu().numpy()
        x_hat_batch = out["x_hat"].detach().cpu().numpy()
        abundance_batch = out["a_map"].detach().cpu().numpy()
        if "uncertainty" in out:
            if diagnostic_sums is None:
                diagnostic_sums = {
                    name: np.zeros((crop_height, crop_width), dtype=np.float32)
                    for name in (
                        "kappa",
                        "uncertainty",
                        "reliability",
                        "posterior_variance",
                        "mixedness_entropy_normalized",
                    )
                }
            diagnostic_batches = {
                name: out[name].detach().cpu().numpy()[:, 0]
                for name in diagnostic_sums
            }
        else:
            diagnostic_batches = None
        endmembers_np = out["endmembers"].detach().cpu().numpy()
        for item_idx, (row, col) in enumerate(zip(rows, cols)):
            patch_full_r1 = int(row) - pad
            patch_full_c1 = int(col) - pad
            patch_full_r2 = patch_full_r1 + patch_size
            patch_full_c2 = patch_full_c1 + patch_size
            overlap_r1 = max(crop_r1, patch_full_r1, 0)
            overlap_c1 = max(crop_c1, patch_full_c1, 0)
            overlap_r2 = min(crop_r2, patch_full_r2, height)
            overlap_c2 = min(crop_c2, patch_full_c2, width)
            if overlap_r2 <= overlap_r1 or overlap_c2 <= overlap_c1:
                continue
            patch_r1 = overlap_r1 - patch_full_r1
            patch_c1 = overlap_c1 - patch_full_c1
            patch_r2 = overlap_r2 - patch_full_r1
            patch_c2 = overlap_c2 - patch_full_c1
            local_r1 = overlap_r1 - crop_r1
            local_c1 = overlap_c1 - crop_c1
            local_r2 = overlap_r2 - crop_r1
            local_c2 = overlap_c2 - crop_c1
            reconstructed_sum[local_r1:local_r2, local_c1:local_c2, :] += np.moveaxis(
                x_hat_batch[item_idx, :, patch_r1:patch_r2, patch_c1:patch_c2],
                0,
                -1,
            )
            abundance_sum[:, local_r1:local_r2, local_c1:local_c2] += abundance_batch[
                item_idx,
                :,
                patch_r1:patch_r2,
                patch_c1:patch_c2,
            ]
            if diagnostic_batches is not None:
                for name, values in diagnostic_batches.items():
                    diagnostic_sums[name][local_r1:local_r2, local_c1:local_c2] += values[
                        item_idx,
                        patch_r1:patch_r2,
                        patch_c1:patch_c2,
                    ]
            weight[local_r1:local_r2, local_c1:local_c2] += 1.0

    safe_weight = np.maximum(weight, 1.0)
    reconstructed = reconstructed_sum / safe_weight[..., None]
    abundance = abundance_sum / safe_weight[None, ...]
    diagnostic_maps = (
        {name: values / safe_weight for name, values in diagnostic_sums.items()}
        if diagnostic_sums is not None
        else None
    )
    original_crop = hsi[crop_r1:crop_r2, crop_c1:crop_c2, :]
    reconstruction_error = np.sqrt(np.mean((original_crop - reconstructed) ** 2, axis=-1))
    original_unit = original_crop / np.clip(
        np.linalg.norm(original_crop, axis=-1, keepdims=True),
        1e-12,
        None,
    )
    reconstructed_unit = reconstructed / np.clip(
        np.linalg.norm(reconstructed, axis=-1, keepdims=True),
        1e-12,
        None,
    )
    reconstruction_sam = np.arccos(
        np.clip(np.sum(original_unit * reconstructed_unit, axis=-1), -1.0 + 1e-6, 1.0 - 1e-6)
    )

    metrics = compute_reconstruction_metrics(original_crop, reconstructed)
    metrics.update(
        {
            "original_min": float(original_crop.min()),
            "original_max": float(original_crop.max()),
            "original_mean": float(original_crop.mean()),
            "reconstructed_min": float(reconstructed.min()),
            "reconstructed_max": float(reconstructed.max()),
            "reconstructed_mean": float(reconstructed.mean()),
        }
    )
    visual_path = save_hapke_full_unmixing_visualization(
        original_crop,
        reconstructed,
        abundance,
        endmembers_np,
        cfg,
        filename=f"{cfg['dataset']['name']}_stageA_hapke_{crop_height}x{crop_width}_unmixing.png",
    )
    uncertainty_visual_path = None
    uncertainty_data_path = None
    if diagnostic_maps is not None:
        uncertainty_visual_path = save_abundance_uncertainty_visualization(
            diagnostic_maps["uncertainty"],
            diagnostic_maps["mixedness_entropy_normalized"],
            abundance,
            reconstruction_sam,
            cfg,
            filename=(
                f"{cfg['dataset']['name']}_stageA_abundance_uncertainty_"
                f"{crop_height}x{crop_width}.png"
            ),
            concentration=diagnostic_maps["kappa"],
            posterior_variance=diagnostic_maps["posterior_variance"],
            reconstruction_rmse=reconstruction_error,
        )
        uncertainty_data_path = (
            Path(cfg["result_dirs"]["txt"])
            / f"{cfg['dataset']['name']}_stageA_abundance_uncertainty_{crop_height}x{crop_width}.npz"
        )
        np.savez_compressed(
            uncertainty_data_path,
            abundance_mean=abundance,
            dominant_endmember=np.argmax(abundance, axis=0).astype(np.int64) + 1,
            maximum_abundance=np.max(abundance, axis=0),
            reconstruction_rmse=reconstruction_error,
            reconstruction_sam=reconstruction_sam,
            **diagnostic_maps,
        )
        metrics["reconstruction_rmse_mean"] = float(reconstruction_error.mean())
        metrics["reconstruction_sam_mean"] = float(reconstruction_sam.mean())
        metrics["uncertainty_rmse_spearman"] = spearman_correlation(
            diagnostic_maps["uncertainty"],
            reconstruction_error,
        )
        metrics["uncertainty_sam_spearman"] = spearman_correlation(
            diagnostic_maps["uncertainty"],
            reconstruction_sam,
        )
        for name, values in diagnostic_maps.items():
            metrics[f"{name}_mean"] = float(values.mean())
            metrics[f"{name}_std"] = float(values.std())
    metrics_path = Path(cfg["result_dirs"]["txt"]) / f"{cfg['dataset']['name']}_stageA_hapke_metrics.txt"
    if isinstance(final_losses, dict):
        final_loss_values = {name: float(value) for name, value in final_losses.items()}
    else:
        final_loss_values = {"loss_hapke": float(final_losses)}

    with metrics_path.open("w", encoding="utf-8") as handle:
        handle.write(f"scope\tcrop_{crop_height}x{crop_width}_patch_overlap_average\n")
        handle.write(f"crop_box\t{crop_r1},{crop_r2},{crop_c1},{crop_c2}\n")
        for name, value in final_loss_values.items():
            handle.write(f"{name}\t{value:.6f}\n")
        handle.write(f"PSNR\t{metrics['PSNR']:.6f}\n")
        handle.write(f"SSIM\t{metrics['SSIM']:.6f}\n")
        handle.write(f"original_min\t{metrics['original_min']:.6f}\n")
        handle.write(f"original_max\t{metrics['original_max']:.6f}\n")
        handle.write(f"original_mean\t{metrics['original_mean']:.6f}\n")
        handle.write(f"reconstructed_min\t{metrics['reconstructed_min']:.6f}\n")
        handle.write(f"reconstructed_max\t{metrics['reconstructed_max']:.6f}\n")
        handle.write(f"reconstructed_mean\t{metrics['reconstructed_mean']:.6f}\n")
        handle.write(f"visualization\t{visual_path}\n")
        if uncertainty_visual_path is not None:
            reliability_reference = float(
                cfg.get("probabilistic_abundance", {}).get("kappa_target", 10.0)
            )
            handle.write(f"reliability_reference_kappa_target\t{reliability_reference:.6f}\n")
            handle.write("reliability_definition\tkappa/(kappa+kappa_target)\n")
            for name in diagnostic_maps:
                handle.write(f"{name}_mean\t{metrics[f'{name}_mean']:.6f}\n")
                handle.write(f"{name}_std\t{metrics[f'{name}_std']:.6f}\n")
            handle.write(f"reconstruction_rmse_mean\t{metrics['reconstruction_rmse_mean']:.6f}\n")
            handle.write(f"reconstruction_sam_mean\t{metrics['reconstruction_sam_mean']:.6f}\n")
            handle.write("stage_b_fusion_gate\tfixed_one\n")
            handle.write("uncertainty_role\tdiagnostic_only\n")
            handle.write(
                f"uncertainty_rmse_spearman\t{metrics['uncertainty_rmse_spearman']:.6f}\n"
            )
            handle.write(
                f"uncertainty_sam_spearman\t{metrics['uncertainty_sam_spearman']:.6f}\n"
            )
            handle.write(f"uncertainty_visualization\t{uncertainty_visual_path}\n")
            handle.write(f"uncertainty_data\t{uncertainty_data_path}\n")
    if uncertainty_visual_path is not None:
        append_log(cfg, f"Stage A uncertainty visualization saved to {uncertainty_visual_path}")
        append_log(cfg, f"Stage A uncertainty maps saved to {uncertainty_data_path}")
    return metrics, visual_path, metrics_path


def evaluate_and_save(
    model,
    test_loader,
    prototype_memory,
    text_embedding,
    loaded,
    cfg,
    device,
    epoch,
    train_metrics,
    class_names,
    prompts,
):
    p_star, class_visual, class_abundance = build_prototype_bank_from_memory(
        model,
        prototype_memory,
        text_embedding,
    )
    pred, target, coords, classification_margin, stage_b_diagnostics = evaluate(
        model,
        test_loader,
        p_star.to(device),
        device,
        collect_classification_margin=True,
        class_abundance=class_abundance.to(device),
        collect_stage_b_diagnostics=True,
        class_visual=class_visual.to(device),
    )
    padding = int(cfg["dataset"]["patch_size"]) // 2
    pred_map = restore_prediction_map(pred, coords, loaded.gt.shape, padding)
    pred_map[loaded.gt == 0] = 0
    oa, aa, kappa, per_class, matrix = compute_sample_metrics(pred, target, loaded.class_names)
    metrics = {
        "test_OA": float(oa),
        "test_per_AA": [float(item["accuracy"]) for item in per_class],
        "test_AA": float(aa),
        "kappa": float(kappa),
    }
    stage_b_summary = summarize_stage_b_diagnostics(
        stage_b_diagnostics,
        classification_margin,
    )
    metrics.update({f"stage_b_{key}": value for key, value in stage_b_summary.items()})
    checkpoint_path = save_model_checkpoint(
        model,
        cfg,
        epoch,
        metrics=metrics,
        prototype_bank=p_star,
        class_visual=class_visual,
        class_abundance=class_abundance,
        class_names=class_names,
        prompts=prompts,
    )
    label_names = {idx + 1: name for idx, name in enumerate(loaded.class_names)}
    visual_path = save_classification_visualization(
        pred_map,
        loaded.gt,
        label_names,
        cfg,
        title=f"Prediction epoch {epoch}",
        filename=f"{cfg['dataset']['name']}_epoch_{epoch:03d}_visualization.png",
        fusion_gate_map=restore_scalar_map(
            classification_margin,
            coords,
            loaded.gt.shape,
            padding,
        ),
        diagnostic_label="Top-2 cosine margin (higher = clearer)",
    )
    stage_b_maps = {
        key: restore_scalar_map(
            stage_b_diagnostics[key],
            coords,
            loaded.gt.shape,
            padding,
        )
        for key in (
            "abundance_discriminability",
            "abundance_teacher_margin",
            "abundance_teacher_correct",
            "relation_kl",
            "abundance_gate",
        )
    }
    stage_b_maps["classification_margin"] = restore_scalar_map(
        classification_margin,
        coords,
        loaded.gt.shape,
        padding,
    )
    stage_b_visual_path = save_stage_b_diagnostics_visualization(
        stage_b_maps,
        cfg,
        filename=f"{cfg['dataset']['name']}_epoch_{epoch:03d}_stageB_diagnostics.png",
        title=f"Stage B diagnostics | epoch {epoch}",
    )
    metrics_path = save_metrics_txt(
        oa,
        aa,
        kappa,
        per_class,
        matrix,
        cfg,
        checkpoint_path=str(checkpoint_path),
        filename=f"{cfg['dataset']['name']}_epoch_{epoch:03d}_metrics.txt",
    )
    with Path(metrics_path).open("a", encoding="utf-8") as handle:
        handle.write("\nfeature_fusion_diagnostics\n")
        handle.write("fusion_gate\tabundance_semantic_discriminability_residual\n")
        handle.write("dirichlet_reliability_role\tstage_a_diagnostic_only\n")
        handle.write(f"abundance_gate_mean\t{train_metrics['abundance_gate_mean']:.8f}\n")
        handle.write(f"abundance_gate_std\t{train_metrics['abundance_gate_std']:.8f}\n")
        handle.write(f"effective_beta_mean\t{train_metrics['effective_beta_mean']:.8f}\n")
        handle.write(f"cos_zv_za_mean\t{train_metrics['cos_zv_za_mean']:.8f}\n")
        handle.write(
            f"cos_zv_za_fusion_mean\t{train_metrics['cos_zv_za_fusion_mean']:.8f}\n"
        )
        handle.write("\nabundance_to_visual_relation_distillation\n")
        handle.write(f"loss_relation_distill\t{train_metrics['loss_relation_distill']:.8f}\n")
        handle.write(f"relation_kl_unweighted\t{train_metrics['relation_kl_unweighted']:.8f}\n")
        handle.write(f"relation_weight_mean\t{train_metrics['relation_weight_mean']:.8f}\n")
        handle.write(
            f"classification_cosine_margin\t"
            f"{train_metrics['classification_cosine_margin']:.8f}\n"
        )
        handle.write("\nstage_b_evaluation_diagnostics\n")
        for key, value in stage_b_summary.items():
            handle.write(f"{key}\t{value:.8f}\n")
        handle.write(f"visualization\t{stage_b_visual_path}\n")
    msg = (
        f"epoch {epoch:03d} | train_loss {train_metrics['loss']:.4f} | "
        f"test OA is {metrics['test_OA']:.2f}, test AA is {metrics['test_AA']:.2f}, "
        f"kappa is {metrics['kappa']:.6f} | checkpoint saved to {checkpoint_path} | "
        f"abundance gate {train_metrics['abundance_gate_mean']:.4f}+/-"
        f"{train_metrics['abundance_gate_std']:.4f} | effective beta "
        f"{train_metrics['effective_beta_mean']:.4f} | cos(z_v,z_a) "
        f"{train_metrics['cos_zv_za_mean']:.4f} | cos(z_v,z_a_tangent) "
        f"{train_metrics['cos_zv_za_fusion_mean']:.4f} | "
        f"relation distill {train_metrics['loss_relation_distill']:.4f} | "
        f"relation weight {train_metrics['relation_weight_mean']:.4f} | cosine margin "
        f"{train_metrics['classification_cosine_margin']:.4f} | "
        f"visualization saved to {visual_path}"
    )
    stage_b_msg = (
        "Stage B diagnostics | abundance discriminability "
        f"{stage_b_summary['abundance_discriminability_mean']:.4f}+/-"
        f"{stage_b_summary['abundance_discriminability_std']:.4f} | "
        f"teacher accuracy {stage_b_summary['abundance_teacher_accuracy']:.2f}% | "
        f"visual relation accuracy {stage_b_summary['visual_relation_accuracy']:.2f}% | "
        f"teacher/visual agreement {stage_b_summary['teacher_visual_agreement']:.2f}% | "
        f"weighted KL {stage_b_summary['relation_weighted_kl_mean']:.4f} | "
        f"gate {stage_b_summary['abundance_gate_mean']:.4f}+/-"
        f"{stage_b_summary['abundance_gate_std']:.4f} | "
        f"figure {stage_b_visual_path}"
    )
    print(msg)
    print(stage_b_msg)
    append_log(cfg, msg)
    append_log(cfg, stage_b_msg)
    append_log(cfg, f"checkpoint saved to {checkpoint_path}")
    append_log(cfg, f"metrics saved to {metrics_path}")
    return metrics, p_star


def main():
    parser = argparse.ArgumentParser(description="Train physics-semantic Hapke CLIP prototype model.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "hymars_holden.json"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    result_dirs = prepare_result_dirs(cfg)
    fixed_seed(int(cfg["training"]["random_seed"]))
    device = torch.device(cfg["training"]["device"])

    dataset_param_msg = format_dataset_hyperparameter_summary(cfg)
    print(dataset_param_msg)
    append_log(cfg, dataset_param_msg)
    loaded, train_dataset, prototype_dataset, test_dataset = create_datasets(cfg)
    train_loader = make_loader(train_dataset, cfg, shuffle=True)
    stats_loader = make_loader(prototype_dataset, cfg, shuffle=False)
    test_loader = make_loader(test_dataset, cfg, shuffle=False)
    hapke_loader, hapke_dataset = make_hapke_loader(loaded.hsi, cfg)

    text_embedding, text_dim, prompts = build_frozen_text_embeddings(cfg["text"], loaded.class_names, device)
    cfg["model"]["text_embedding_dim"] = int(text_dim)
    num_bands = int(loaded.hsi.shape[-1])
    num_classes = len(loaded.class_names)
    endmember_initialization = load_endmember_initialization(cfg, loaded.hsi)
    endmember_visual_path = save_endmember_library_ssa_visualization(
        endmember_initialization,
        cfg,
    )
    model = PhysicsSemanticPrototypeNet(
        num_bands,
        num_classes,
        text_dim,
        cfg,
        endmember_initialization=endmember_initialization,
    ).to(device)
    param_msg = format_model_parameter_summary(model)
    init_msg = format_endmember_initialization(endmember_initialization)
    print(param_msg)
    print(init_msg)
    print(f"Endmember library visualization saved to {endmember_visual_path}")

    save_json(
        {"class_names": loaded.class_names, "prompts": prompts},
        Path(result_dirs["txt"]) / f"{cfg['dataset']['name']}_prompts.json",
    )
    split_msg = (
        f"10-shot split | train samples: {len(train_dataset)} | "
        f"test samples: {len(test_dataset)} | classes: {loaded.class_names}"
    )
    hapke_data_msg = (
        f"Stage A Hapke full-image patches | samples: {len(hapke_dataset)} | "
        f"patch_size: {hapke_dataset.patch_size} | stride: {hapke_dataset.stride} | "
        f"grid: {len(hapke_dataset.rows)}x{len(hapke_dataset.cols)}"
    )
    print(split_msg)
    print(hapke_data_msg)
    append_log(cfg, param_msg)
    append_log(cfg, init_msg)
    append_log(cfg, f"Endmember library visualization saved to {endmember_visual_path}")
    append_log(cfg, split_msg)
    append_log(cfg, hapke_data_msg)

    model.set_hapke_trainable(True)
    hapke_param_msg = "Stage A " + format_model_parameter_summary(model)
    print(hapke_param_msg)
    append_log(cfg, hapke_param_msg)
    hapke_optimizer = torch.optim.AdamW(model.hapke_branch.parameters(), lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"]))
    hapke_epochs = int(cfg["training"]["hapke_warmup_epochs"])
    stage_progress = tqdm(range(1, hapke_epochs + 1), desc="Stage A Hapke warmup", dynamic_ncols=True)
    for epoch in stage_progress:
        hapke_epoch_metrics = train_hapke_epoch(model, hapke_loader, hapke_optimizer, cfg, device, epoch)
        postfix = dict(
            epoch=epoch,
            loss=f"{hapke_epoch_metrics['loss_hapke']:.4f}",
            recon=f"{hapke_epoch_metrics['loss_recon']:.4f}",
            sam=f"{hapke_epoch_metrics['loss_sam']:.4f}",
            anchor=f"{hapke_epoch_metrics['loss_anchor']:.4f}",
        )
        if "uncertainty_mean" in hapke_epoch_metrics:
            postfix["u"] = f"{hapke_epoch_metrics['uncertainty_mean']:.4f}"
            postfix["abd_kappa"] = f"{hapke_epoch_metrics['kappa_mean']:.2f}"
        stage_progress.set_postfix(**postfix)
        uncertainty_msg = format_stage_a_uncertainty_metrics(epoch, hapke_epoch_metrics)
        if uncertainty_msg is not None:
            append_log(cfg, uncertainty_msg)
    stage_a_metrics, stage_a_visual_path, stage_a_metrics_path = evaluate_stage_a_full_unmixing(
        model,
        loaded.hsi,
        loaded.gt,
        cfg,
        device,
        hapke_epoch_metrics,
    )
    stage_a_msg = (
        f"Stage A finished | final hapke loss {hapke_epoch_metrics['loss_hapke']:.4f} | "
        f"recon {hapke_epoch_metrics['loss_recon']:.6f} | "
        f"sam {hapke_epoch_metrics['loss_sam']:.6f} | "
        f"anchor {hapke_epoch_metrics['loss_anchor']:.6f} | "
        f"crop PSNR {stage_a_metrics['PSNR']:.4f} | crop SSIM {stage_a_metrics['SSIM']:.6f} | "
        f"x_hat range {stage_a_metrics['reconstructed_min']:.4f}-{stage_a_metrics['reconstructed_max']:.4f} "
        f"mean {stage_a_metrics['reconstructed_mean']:.4f} | "
        f"visualization saved to {stage_a_visual_path} | metrics saved to {stage_a_metrics_path}"
    )
    print(stage_a_msg)
    append_log(cfg, stage_a_msg)

    class_visual, class_abundance = compute_class_statistics(
        model,
        stats_loader,
        num_classes=model.num_classes,
        num_endmembers=model.num_endmembers,
        embedding_dim=model.embedding_dim,
        device=device,
    )
    prototype_momentum = float(cfg["training"].get("prototype_momentum", 0.9))
    prototype_memory = PrototypeMemory(class_visual, class_abundance, momentum=prototype_momentum)
    prototype_msg = (
        "Prototype architecture: discriminability_gated_abundance_with_relation_distillation | "
        "Prototype bank update | initialize from all few-shot samples after Stage A, "
        "then EMA update of visual features and abundance from each training batch | "
        f"momentum: {prototype_momentum:.4f}"
    )
    print(prototype_msg)
    append_log(cfg, prototype_msg)

    best_oa = -1.0
    total_epoch = 0
    last_eval_epoch = None
    last_eval_metrics = None
    model.set_hapke_trainable(False)
    cls_param_msg = "Stage B " + format_model_parameter_summary(model)
    print(cls_param_msg)
    append_log(cfg, cls_param_msg)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"]))
    classification_epochs = int(cfg["training"]["classification_epochs"])
    eval_every = int(cfg["training"].get("eval_every", cfg["training"]["checkpoint_every"]))
    stage_progress = tqdm(range(1, classification_epochs + 1), desc="Stage B Prototype training", dynamic_ncols=True)
    for epoch in stage_progress:
        total_epoch += 1
        _, _, train_metrics = train_classifier_epoch(model, train_loader, prototype_memory, optimizer, text_embedding, cfg, device, epoch, include_hapke=False)
        metrics = None
        should_eval = (epoch % eval_every == 0) or (epoch == classification_epochs)
        if should_eval:
            metrics, _ = evaluate_and_save(
                model,
                test_loader,
                prototype_memory,
                text_embedding,
                loaded,
                cfg,
                device,
                total_epoch,
                train_metrics,
                loaded.class_names,
                prompts,
            )
            last_eval_epoch = total_epoch
            last_eval_metrics = metrics
        stage_progress.set_postfix(
            epoch=total_epoch,
            loss=f"{train_metrics['loss']:.4f}",
            rel=f"{train_metrics['loss_relation_distill']:.3f}",
            margin=f"{train_metrics['classification_cosine_margin']:.3f}",
            OA="-" if metrics is None else f"{metrics['test_OA']:.2f}",
            AA="-" if metrics is None else f"{metrics['test_AA']:.2f}",
        )
        if metrics is not None:
            best_oa = max(best_oa, metrics["test_OA"])

    model.set_hapke_trainable(True)
    joint_param_msg = "Stage C " + format_model_parameter_summary(model)
    print(joint_param_msg)
    append_log(cfg, joint_param_msg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"]))
    joint_epochs = int(cfg["training"]["joint_refinement_epochs"])
    stage_progress = tqdm(range(1, joint_epochs + 1), desc="Stage C Joint refinement", dynamic_ncols=True)
    for epoch in stage_progress:
        total_epoch += 1
        _, _, train_metrics = train_classifier_epoch(model, train_loader, prototype_memory, optimizer, text_embedding, cfg, device, epoch, include_hapke=True)
        metrics = None
        should_eval = (total_epoch % eval_every == 0) or (epoch == joint_epochs)
        if should_eval:
            metrics, _ = evaluate_and_save(
                model,
                test_loader,
                prototype_memory,
                text_embedding,
                loaded,
                cfg,
                device,
                total_epoch,
                train_metrics,
                loaded.class_names,
                prompts,
            )
            last_eval_epoch = total_epoch
            last_eval_metrics = metrics
        stage_progress.set_postfix(
            epoch=total_epoch,
            loss=f"{train_metrics['loss']:.4f}",
            rel=f"{train_metrics['loss_relation_distill']:.3f}",
            margin=f"{train_metrics['classification_cosine_margin']:.3f}",
            OA="-" if metrics is None else f"{metrics['test_OA']:.2f}",
            AA="-" if metrics is None else f"{metrics['test_AA']:.2f}",
        )
        if metrics is not None:
            best_oa = max(best_oa, metrics["test_OA"])

    p_star, final_class_visual, final_class_abundance = build_prototype_bank_from_memory(model, prototype_memory, text_embedding)
    if last_eval_epoch == total_epoch and last_eval_metrics is not None:
        metrics = dict(last_eval_metrics)
    else:
        pred, target, _ = evaluate(
            model,
            test_loader,
            p_star.to(device),
            device,
            class_abundance=final_class_abundance.to(device),
        )
        oa, aa, kappa, per_class, _ = compute_sample_metrics(pred, target, loaded.class_names)
        metrics = {
            "test_OA": float(oa),
            "test_per_AA": [float(item["accuracy"]) for item in per_class],
            "test_AA": float(aa),
            "kappa": float(kappa),
        }
    metrics["final"] = True
    final_path = save_model_checkpoint(
        model,
        cfg,
        total_epoch,
        metrics=metrics,
        filename=f"{cfg['dataset']['name']}_final.pth",
        prototype_bank=p_star,
        class_visual=final_class_visual,
        class_abundance=final_class_abundance,
        class_names=loaded.class_names,
        prompts=prompts,
    )
    prototype_path = save_prototype_checkpoint(
        cfg,
        total_epoch,
        p_star,
        final_class_visual,
        final_class_abundance,
        metrics=metrics,
        class_names=loaded.class_names,
        prompts=prompts,
        prototype_momentum=prototype_momentum,
    )
    append_log(cfg, f"final model saved to {final_path}")
    append_log(cfg, f"final EMA prototype saved to {prototype_path}")
    append_log(cfg, "Current experment have been finished.\n")
    print(f"finished | final OA {metrics['test_OA']:.2f} | checkpoint {final_path} | prototype {prototype_path}")


if __name__ == "__main__":
    main()
