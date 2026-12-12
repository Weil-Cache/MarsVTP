import json
import random
from pathlib import Path

import numpy as np
import torch


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    root = Path(__file__).resolve().parent
    for section, key in (
        ("dataset", "dataroot"),
        ("text", "attribute_path"),
        ("text", "pretrain_loc"),
        ("endmember_library", "root"),
        ("endmember_library", "wavelength_path"),
        ("training", "results_dir"),
    ):
        value = Path(config[section][key])
        if not value.is_absolute():
            config[section][key] = str(root / value)
    return config


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def fixed_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


class AverageMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.total += float(value) * n
        self.count += int(n)

    @property
    def avg(self):
        return self.total / max(self.count, 1)


def count_model_parameters(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


def format_parameter_count(value):
    if value >= 1_000_000:
        return f"{value:,} ({value / 1_000_000:.3f}M)"
    if value >= 1_000:
        return f"{value:,} ({value / 1_000:.3f}K)"
    return f"{value:,}"


def format_model_parameter_summary(model):
    total, trainable, frozen = count_model_parameters(model)
    return (
        "Model parameters | "
        f"total: {format_parameter_count(total)} | "
        f"trainable: {format_parameter_count(trainable)} | "
        f"frozen: {format_parameter_count(frozen)}"
    )


def format_dataset_hyperparameter_summary(cfg, loaded=None):
    dataset_cfg = cfg["dataset"]
    text_cfg = cfg.get("text", {})
    visualization_cfg = cfg.get("visualization", {})
    configured_labels = dataset_cfg.get("class_labels")
    if loaded is not None:
        class_count = len(loaded.class_names)
    elif isinstance(configured_labels, (dict, list)):
        class_count = len(configured_labels)
    else:
        class_count = "unknown"
    return (
        "Dataset access hyperparameters | "
        f"name: {dataset_cfg.get('name')} | "
        f"dataroot: {dataset_cfg.get('dataroot')} | "
        f"img: {dataset_cfg.get('img')} | "
        f"gt: {dataset_cfg.get('gt')} | "
        f"class_count: {class_count} | "
        f"train_num: {dataset_cfg.get('train_num')} | "
        f"patch_size: {dataset_cfg.get('patch_size')} | "
        f"batch_size: {dataset_cfg.get('batch_size')} | "
        f"num_workers: {dataset_cfg.get('num_workers')} | "
        f"pin_memory: {dataset_cfg.get('pin_memory')} | "
        f"flip_augmentation: {dataset_cfg.get('flip_augmentation')} | "
        f"radiation_augmentation: {dataset_cfg.get('radiation_augmentation')} | "
        f"mixture_augmentation: {dataset_cfg.get('mixture_augmentation')} | "
        f"class_color_count: {len(visualization_cfg.get('class_colors', {}))} | "
        f"attribute_path: {text_cfg.get('attribute_path')}"
    )
