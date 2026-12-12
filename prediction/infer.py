import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.datasets import MarsPatchDataset, create_fewshot_masks, load_dataset
from models import PhysicsSemanticPrototypeNet
from result_utils import (
    OUTPUT_PREFIX,
    compute_sample_metrics,
    prepare_result_dirs,
    restore_prediction_map,
    save_classification_map,
    save_classification_visualization,
    save_metrics_txt,
    save_multi_tsne_visualization,
)
from utils import format_dataset_hyperparameter_summary, format_model_parameter_summary, load_config


@torch.no_grad()
def run_labeled_inference(
    model,
    loader,
    prototype_bank,
    device,
    collect_features=False,
    class_abundance=None,
):
    pred, target, coords = [], [], []
    classification_margins = []
    features = {
        "z_v": [],
        "z_a": [],
        "z_a_fusion": [],
        "z": [],
        "a_center": [],
        "abundance_discriminability": [],
        "abundance_gate": [],
        "effective_beta": [],
    }
    model.eval()
    index = 0
    for batch in tqdm(loader, desc="Inference", dynamic_ncols=True):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        out = model.forward_inference(
            x,
            prototype_bank,
            class_abundance=class_abundance,
        )
        pred.extend(out["pred"].detach().cpu().numpy().tolist())
        target.extend(y.detach().cpu().numpy().tolist())
        top_two = out["logits"].topk(k=2, dim=1).values
        cosine_margin = (
            (top_two[:, 0] - top_two[:, 1])
            * model.log_temperature.exp().clamp_min(1e-4)
        )
        classification_margins.extend(cosine_margin.cpu().numpy().tolist())
        if collect_features:
            for key in features:
                features[key].append(out[key].detach().cpu().numpy())
        batch_size = x.shape[0]
        coords.extend(loader.dataset.indices[index:index + batch_size].tolist())
        index += batch_size
    feature_array = {key: np.concatenate(value, axis=0) for key, value in features.items()} if collect_features else None
    return (
        np.array(pred),
        np.array(target),
        np.array(coords),
        np.asarray(classification_margins, dtype=np.float32),
        feature_array,
    )


@torch.no_grad()
def run_all_labeled_inference(model, loader, prototype_bank, device, class_abundance=None):
    pred, coords = [], []
    model.eval()
    index = 0
    for batch in tqdm(loader, desc="All-labeled-pixel inference", dynamic_ncols=True):
        x = batch["x"].to(device)
        out = model.forward_inference(
            x,
            prototype_bank,
            class_abundance=class_abundance,
        )
        pred.extend(out["pred"].detach().cpu().numpy().tolist())
        batch_size = x.shape[0]
        coords.extend(loader.dataset.indices[index:index + batch_size].tolist())
        index += batch_size
    return np.asarray(pred, dtype=np.int64), np.asarray(coords, dtype=np.int64)


def sample_indices_for_tsne(labels, max_samples, seed):
    labels = np.asarray(labels, dtype=np.int64)
    max_samples = int(max_samples)
    if max_samples <= 0 or labels.shape[0] <= max_samples:
        return np.arange(labels.shape[0], dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    selected = []
    classes = np.unique(labels)
    per_class = max(1, max_samples // max(1, len(classes)))
    for cls in classes:
        cls_indices = np.flatnonzero(labels == cls)
        take = min(cls_indices.shape[0], per_class)
        selected.extend(rng.choice(cls_indices, size=take, replace=False).tolist())

    if len(selected) < max_samples:
        selected_set = set(selected)
        remaining = np.array([idx for idx in range(labels.shape[0]) if idx not in selected_set], dtype=np.int64)
        if remaining.shape[0] > 0:
            take = min(max_samples - len(selected), remaining.shape[0])
            selected.extend(rng.choice(remaining, size=take, replace=False).tolist())

    selected = np.array(selected[:max_samples], dtype=np.int64)
    rng.shuffle(selected)
    return selected


def compute_tsne_points(features, random_seed):
    try:
        from sklearn.manifold import TSNE
    except Exception as exc:
        raise RuntimeError("t-SNE visualization requires scikit-learn. Install it with `pip install scikit-learn`.") from exc

    if features.shape[0] < 3:
        raise ValueError(f"t-SNE requires at least 3 samples, got {features.shape[0]}")
    perplexity = min(30.0, max(1.0, (features.shape[0] - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=int(random_seed),
    )
    return tsne.fit_transform(features)


def compute_prototype_similarity_matrix(prototype_bank):
    prototypes = torch.nn.functional.normalize(prototype_bank.detach(), dim=-1)
    return (prototypes @ prototypes.t()).detach().cpu().numpy()


def format_prototype_similarity_matrix(similarity, class_names):
    lines = ["prototype_class_labels"]
    for idx, name in enumerate(class_names, start=1):
        lines.append(f"{idx}\t{name}")
    lines.append("")
    lines.append("prototype_cosine_similarity_matrix_rows_cols_labels")
    lines.append("label\t" + "\t".join(str(idx) for idx in range(1, len(class_names) + 1)))
    for idx, row in enumerate(similarity, start=1):
        values = "\t".join(f"{float(value):.6f}" for value in row)
        lines.append(f"{idx}\t{values}")
    return "\n".join(lines)


def append_prototype_similarity_to_metrics(metrics_path, similarity_text):
    with Path(metrics_path).open("a", encoding="utf-8") as handle:
        handle.write("\n\n")
        handle.write(similarity_text)
        handle.write("\n")


def compute_feature_fusion_diagnostics(features):
    z_v = np.asarray(features["z_v"], dtype=np.float32)
    z_a = np.asarray(features["z_a"], dtype=np.float32)
    z_a_fusion = np.asarray(features["z_a_fusion"], dtype=np.float32)
    z = np.asarray(features["z"], dtype=np.float32)

    def normalize(array):
        norm = np.linalg.norm(array, axis=1, keepdims=True)
        return array / np.clip(norm, 1e-12, None)

    z_v_norm = normalize(z_v)
    z_a_norm = normalize(z_a)
    z_a_fusion_norm = normalize(z_a_fusion)
    z_norm = normalize(z)
    cos_z_zv = np.sum(z_norm * z_v_norm, axis=1)
    cos_z_za = np.sum(z_norm * z_a_norm, axis=1)
    cos_zv_za = np.sum(z_v_norm * z_a_norm, axis=1)
    cos_zv_za_fusion = np.sum(z_v_norm * z_a_fusion_norm, axis=1)
    delta_z_zv = np.linalg.norm(z - z_v, axis=1)
    diagnostics = {
        "cos_z_zv_mean": float(np.mean(cos_z_zv)),
        "cos_z_zv_std": float(np.std(cos_z_zv)),
        "cos_z_za_mean": float(np.mean(cos_z_za)),
        "cos_z_za_std": float(np.std(cos_z_za)),
        "cos_zv_za_mean": float(np.mean(cos_zv_za)),
        "cos_zv_za_std": float(np.std(cos_zv_za)),
        "cos_zv_za_fusion_mean": float(np.mean(cos_zv_za_fusion)),
        "cos_zv_za_fusion_std": float(np.std(cos_zv_za_fusion)),
        "delta_z_zv_l2_mean": float(np.mean(delta_z_zv)),
        "delta_z_zv_l2_std": float(np.std(delta_z_zv)),
    }
    if "abundance_gate" in features:
        discriminability = np.asarray(
            features["abundance_discriminability"],
            dtype=np.float32,
        )
        gate = np.asarray(features["abundance_gate"], dtype=np.float32)
        effective_beta = np.asarray(features["effective_beta"], dtype=np.float32)
        diagnostics.update(
            {
                "abundance_discriminability_mean": float(np.mean(discriminability)),
                "abundance_discriminability_std": float(np.std(discriminability)),
                "abundance_gate_mean": float(np.mean(gate)),
                "abundance_gate_std": float(np.std(gate)),
                "effective_beta_mean": float(np.mean(effective_beta)),
                "effective_beta_std": float(np.std(effective_beta)),
            }
        )
    return diagnostics


def compute_feature_boundary_diagnostics(features, labels, prototype_bank):
    labels = np.asarray(labels, dtype=np.int64)

    def normalize(array):
        array = np.asarray(array, dtype=np.float32)
        return array / np.clip(np.linalg.norm(array, axis=1, keepdims=True), 1e-12, None)

    def center_statistics(name, values):
        values = normalize(values)
        classes = np.unique(labels)
        centers = normalize(
            np.stack([values[labels == cls].mean(axis=0) for cls in classes], axis=0)
        )
        class_to_index = {int(cls): idx for idx, cls in enumerate(classes)}
        own_centers = centers[np.array([class_to_index[int(cls)] for cls in labels])]
        own_similarity = np.sum(values * own_centers, axis=1)
        center_similarity = values @ centers.T
        for row, cls in enumerate(labels):
            center_similarity[row, class_to_index[int(cls)]] = -np.inf
        nearest_other = np.max(center_similarity, axis=1)
        margin = own_similarity - nearest_other
        return {
            f"{name}_class_center_similarity_mean": float(np.mean(own_similarity)),
            f"{name}_nearest_other_center_similarity_mean": float(np.mean(nearest_other)),
            f"{name}_class_center_margin_mean": float(np.mean(margin)),
            f"{name}_class_center_margin_p05": float(np.percentile(margin, 5)),
        }

    diagnostics = {}
    diagnostics.update(center_statistics("visual", features["z_v"]))
    diagnostics.update(center_statistics("fused", features["z"]))

    fused = normalize(features["z"])
    prototypes = normalize(prototype_bank.detach().cpu().numpy())
    similarities = fused @ prototypes.T
    true_similarity = similarities[np.arange(labels.shape[0]), labels]
    similarities[np.arange(labels.shape[0]), labels] = -np.inf
    hard_negative_similarity = np.max(similarities, axis=1)
    classification_margin = true_similarity - hard_negative_similarity
    diagnostics.update(
        {
            "classifier_true_prototype_similarity_mean": float(np.mean(true_similarity)),
            "classifier_hard_negative_similarity_mean": float(np.mean(hard_negative_similarity)),
            "classifier_cosine_margin_mean": float(np.mean(classification_margin)),
            "classifier_cosine_margin_std": float(np.std(classification_margin)),
            "classifier_cosine_margin_p05": float(np.percentile(classification_margin, 5)),
            "classifier_nonpositive_margin_fraction": float(np.mean(classification_margin <= 0.0)),
        }
    )
    return diagnostics


def format_feature_boundary_diagnostics(diagnostics):
    lines = ["feature_boundary_diagnostics"]
    for key, value in diagnostics.items():
        lines.append(f"{key}\t{value:.8f}")
    return "\n".join(lines)


def format_feature_fusion_diagnostics(beta_value, diagnostics=None):
    lines = ["feature_fusion_diagnostics"]
    lines.append(f"beta\t{beta_value:.8f}")
    lines.append(f"abs_beta\t{abs(beta_value):.8f}")
    lines.append("fusion_gate\tabundance_semantic_discriminability_residual")
    lines.append("dirichlet_reliability_role\tstage_a_diagnostic_only")
    lines.append("abundance_fusion_geometry\tvisual_tangent_projection")
    if diagnostics is not None:
        for key, value in diagnostics.items():
            lines.append(f"{key}\t{value:.8f}")
    return "\n".join(lines)


def format_prototype_fusion_summary(model):
    lines = ["prototype_fusion_architecture\tvisual_text_abundance_weighted_fusion"]
    lines.append(f"gamma\t{model.text_abundance_fusion.gamma.detach().cpu().item():.8f}")
    lines.append(f"eta\t{model.prototype_fusion.eta.detach().cpu().item():.8f}")
    lines.append(f"visual_weight\t{torch.sigmoid(model.prototype_fusion.eta).detach().cpu().item():.8f}")
    lines.append("abundance_role\tphysical_prototype_added_to_text")
    lines.append("sample_abundance_confidence_gate\tsemantic_discriminability_residual")
    lines.append(f"abundance_gate_strength\t{model.abundance_gate_strength:.8f}")
    lines.append(
        "abundance_discriminability_temperature\t"
        f"{model.abundance_discriminability_temperature:.8f}"
    )
    lines.append("prototype_abundance_gate\tdisabled")
    lines.append("observation_role\tweighted_fused_feature_prototype")
    lines.append("prototype_memory\tfused_features_and_abundance_batch_ema")
    return "\n".join(lines)


def append_text_to_metrics(metrics_path, text):
    with Path(metrics_path).open("a", encoding="utf-8") as handle:
        handle.write("\n\n")
        handle.write(text)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Run inference without CLIP.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "hymars_holden.json"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tsne", action="store_true", help="Save a t-SNE visualization of inference features.")
    parser.add_argument("--tsne-max-samples", type=int, default=3000, help="Maximum samples used for t-SNE. Use 0 for all samples.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    result_dirs = prepare_result_dirs(cfg)
    checkpoint_path = args.checkpoint or str(
        PROJECT_ROOT / "Results" / "Checkpoints" / f"{cfg['dataset']['name']}_final.pth"
    )
    device = torch.device(cfg["training"]["device"])

    print(format_dataset_hyperparameter_summary(cfg))
    checkpoint = torch.load(checkpoint_path, map_location=device)
    loaded = load_dataset(cfg["dataset"])
    pad = int(cfg["dataset"]["patch_size"]) // 2
    padded_hsi = np.pad(loaded.hsi, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    padded_gt = np.pad(loaded.gt, ((pad, pad), (pad, pad)), mode="constant")
    _, test_gt = create_fewshot_masks(
        padded_gt,
        train_num=cfg["dataset"]["train_num"],
        seed=cfg["training"]["random_seed"],
    )
    dataset = MarsPatchDataset(
        padded_hsi,
        test_gt,
        patch_size=cfg["dataset"]["patch_size"],
        augment=False,
        dataset_cfg=cfg["dataset"],
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"].get("num_workers", 0)),
        pin_memory=bool(cfg["dataset"].get("pin_memory", True)),
    )

    text_dim = int(checkpoint["config"]["model"]["text_embedding_dim"])
    model = PhysicsSemanticPrototypeNet(
        num_bands=int(loaded.hsi.shape[-1]),
        num_classes=len(loaded.class_names),
        text_dim=text_dim,
        cfg=checkpoint["config"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.reset_fixed_beta()
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    print("Inference " + format_model_parameter_summary(model))
    beta_value = float(model.beta.detach().cpu().item())
    fusion_diagnostics_text = format_feature_fusion_diagnostics(beta_value)
    print(fusion_diagnostics_text)
    prototype_fusion_text = format_prototype_fusion_summary(model)
    print(prototype_fusion_text)
    prototype_bank = checkpoint["prototype_bank"].to(device)
    class_abundance = checkpoint.get("class_abundance_memory")
    if class_abundance is not None:
        class_abundance = class_abundance.to(device)
    else:
        print(
            "Warning: checkpoint has no class_abundance_memory; "
            "abundance semantic gate falls back to one."
        )
    prototype_similarity = compute_prototype_similarity_matrix(prototype_bank)
    prototype_similarity_text = format_prototype_similarity_matrix(prototype_similarity, loaded.class_names)
    print(prototype_similarity_text)

    all_labeled_dataset = MarsPatchDataset(
        padded_hsi,
        padded_gt,
        patch_size=cfg["dataset"]["patch_size"],
        augment=False,
        dataset_cfg=cfg["dataset"],
    )
    expected_labeled_pixels = int(np.count_nonzero(loaded.gt))
    if len(all_labeled_dataset) != expected_labeled_pixels:
        raise RuntimeError(
            f"All-labeled dataset contains {len(all_labeled_dataset)} pixels; "
            f"expected {expected_labeled_pixels}"
        )
    all_labeled_loader = DataLoader(
        all_labeled_dataset,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"].get("num_workers", 0)),
        pin_memory=bool(cfg["dataset"].get("pin_memory", True)),
    )
    all_labeled_pred, all_labeled_coords = run_all_labeled_inference(
        model,
        all_labeled_loader,
        prototype_bank,
        device,
        class_abundance=class_abundance,
    )
    all_labeled_pred_map = restore_prediction_map(
        all_labeled_pred,
        all_labeled_coords,
        loaded.gt.shape,
        pad,
    )
    label_names = {idx + 1: name for idx, name in enumerate(loaded.class_names)}
    all_labeled_visual_path = save_classification_map(
        all_labeled_pred_map,
        label_names,
        cfg,
        filename=f"{OUTPUT_PREFIX}{cfg['dataset']['name']}_all_labeled_classification.png",
    )

    pred, target, coords, classification_margin, features = run_labeled_inference(
        model,
        loader,
        prototype_bank,
        device,
        collect_features=args.tsne,
        class_abundance=class_abundance,
    )
    pred_map = restore_prediction_map(pred, coords, loaded.gt.shape, pad)
    pred_map[loaded.gt == 0] = 0
    classification_margin_map = np.full(loaded.gt.shape, np.nan, dtype=np.float32)
    margin_rows = coords[:, 0].astype(int) - pad
    margin_cols = coords[:, 1].astype(int) - pad
    valid_margin = (
        (margin_rows >= 0)
        & (margin_rows < loaded.gt.shape[0])
        & (margin_cols >= 0)
        & (margin_cols < loaded.gt.shape[1])
    )
    classification_margin_map[margin_rows[valid_margin], margin_cols[valid_margin]] = (
        classification_margin[valid_margin]
    )
    visual_path = save_classification_visualization(
        pred_map,
        loaded.gt,
        label_names,
        cfg,
        title="Inference prediction",
        filename=f"{OUTPUT_PREFIX}{cfg['dataset']['name']}_classification.png",
        fusion_gate_map=classification_margin_map,
        diagnostic_label="Top-2 cosine margin (higher = clearer)",
    )
    oa, aa, kappa, per_class, matrix = compute_sample_metrics(pred, target, loaded.class_names)
    metrics_path = save_metrics_txt(
        oa,
        aa,
        kappa,
        per_class,
        matrix,
        cfg,
        checkpoint_path=checkpoint_path,
        filename=f"{OUTPUT_PREFIX}{cfg['dataset']['name']}_metrics.txt",
    )
    append_prototype_similarity_to_metrics(metrics_path, prototype_similarity_text)
    append_text_to_metrics(metrics_path, prototype_fusion_text)
    if features is not None:
        fusion_diagnostics = compute_feature_fusion_diagnostics(features)
        fusion_diagnostics_text = format_feature_fusion_diagnostics(beta_value, fusion_diagnostics)
        # print(fusion_diagnostics_text)
    append_text_to_metrics(metrics_path, fusion_diagnostics_text)
    if features is not None:
        boundary_diagnostics = compute_feature_boundary_diagnostics(
            features,
            target,
            prototype_bank,
        )
        append_text_to_metrics(
            metrics_path,
            format_feature_boundary_diagnostics(boundary_diagnostics),
        )
    tsne_path = None
    raw_abundance_tsne_path = None
    if args.tsne:
        try:
            tsne_indices = sample_indices_for_tsne(
                target,
                args.tsne_max_samples,
                cfg["training"]["random_seed"],
            )
            tsne_labels = target[tsne_indices]
            tsne_misclassified = pred[tsne_indices] != tsne_labels
            prototype_features = torch.nn.functional.normalize(prototype_bank.detach(), dim=-1).cpu().numpy()
            fused_with_prototypes = np.concatenate(
                [features["z"][tsne_indices], prototype_features],
                axis=0,
            )
            fused_with_prototypes_points = compute_tsne_points(
                fused_with_prototypes,
                cfg["training"]["random_seed"],
            )
            fused_sample_points = fused_with_prototypes_points[: tsne_indices.shape[0]]
            prototype_points = fused_with_prototypes_points[tsne_indices.shape[0] :]
            prototype_labels = np.arange(prototype_features.shape[0], dtype=np.int64)
            tsne_panels = [
                (
                    "z_v visual encoder",
                    compute_tsne_points(features["z_v"][tsne_indices], cfg["training"]["random_seed"]),
                    {"highlight_mask": tsne_misclassified},
                ),
                (
                    "z_a abundance encoder",
                    compute_tsne_points(features["z_a"][tsne_indices], cfg["training"]["random_seed"]),
                    {"highlight_mask": tsne_misclassified},
                ),
                (
                    "z fused classifier feature + prototypes",
                    fused_sample_points,
                    {
                        "points": prototype_points,
                        "labels": prototype_labels,
                        "highlight_mask": tsne_misclassified,
                    },
                ),
            ]
            tsne_path = save_multi_tsne_visualization(
                tsne_panels,
                tsne_labels,
                label_names,
                cfg,
                title=f"Inference t-SNE features | {cfg['dataset']['name']} | samples {tsne_labels.shape[0]}",
                filename=f"{OUTPUT_PREFIX}{cfg['dataset']['name']}_tsne.png",
            )
            raw_abundance_tsne_path = save_multi_tsne_visualization(
                [
                    (
                        "a_center raw abundance",
                        compute_tsne_points(features["a_center"][tsne_indices], cfg["training"]["random_seed"]),
                        {"highlight_mask": tsne_misclassified},
                    ),
                ],
                tsne_labels,
                label_names,
                cfg,
                title=f"Inference t-SNE raw abundance | {cfg['dataset']['name']} | samples {tsne_labels.shape[0]}",
                filename=f"{OUTPUT_PREFIX}{cfg['dataset']['name']}_raw_abundance_tsne.png",
            )
        except Exception as exc:
            print(f"t-SNE visualization skipped: {exc}")
    print(f"inference visualization saved to {visual_path}")
    print(f"all-labeled-pixel classification map saved to {all_labeled_visual_path}")
    if tsne_path is not None:
        print(f"inference t-SNE visualization saved to {tsne_path}")
    if raw_abundance_tsne_path is not None:
        print(f"inference raw abundance t-SNE visualization saved to {raw_abundance_tsne_path}")
    print(f"inference metrics saved to {metrics_path}")
    print(f"OA: {oa:.4f}, AA: {aa:.4f}, kappa: {kappa:.6f}")


if __name__ == "__main__":
    main()
