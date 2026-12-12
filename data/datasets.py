import os
from dataclasses import dataclass

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class HyperspectralData:
    hsi: np.ndarray
    gt: np.ndarray
    class_names: list
    raw_label_values: dict


def _read_first_array(mat_path):
    mat = sio.loadmat(mat_path)
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        if isinstance(value, np.ndarray):
            return np.asarray(value)
    raise ValueError(f"No ndarray payload found in {mat_path}")


def _remap_gt(gt, label_values):
    remapped = np.zeros_like(gt, dtype=np.int64)
    for new_label, raw_label in enumerate(label_values.values()):
        remapped[gt == raw_label] = new_label + 1
    return remapped


def _coerce_label_values(dataset_cfg):
    configured = dataset_cfg.get("class_labels")
    if configured is None:
        raise KeyError(f"dataset.class_labels is required for dataset '{dataset_cfg.get('name')}'")

    if isinstance(configured, list):
        label_values = {str(class_name): idx + 1 for idx, class_name in enumerate(configured)}
    elif isinstance(configured, dict):
        label_values = {str(class_name): int(raw_label) for class_name, raw_label in configured.items()}
    else:
        raise TypeError("dataset.class_labels must be a list of class names or a class-to-label mapping")
    if not label_values:
        raise ValueError("dataset.class_labels must not be empty")
    return label_values


def load_dataset(dataset_cfg):
    dataroot = dataset_cfg["dataroot"]
    img_path = os.path.join(dataroot, dataset_cfg["img"])
    gt_path = os.path.join(dataroot, dataset_cfg["gt"])

    hsi = _read_first_array(img_path).astype(np.float32)
    gt = np.squeeze(_read_first_array(gt_path)).astype(np.int64)
    if hsi.ndim != 3:
        raise ValueError(f"Expected HSI shape H x W x B, got {hsi.shape}")
    if gt.shape != hsi.shape[:2]:
        raise ValueError(f"GT shape {gt.shape} does not match HSI spatial shape {hsi.shape[:2]}")

    nan_mask = np.isnan(hsi.sum(axis=-1))
    if np.any(nan_mask):
        hsi[nan_mask] = 0
        gt[nan_mask] = 0

    label_values = _coerce_label_values(dataset_cfg)
    remapped_gt = _remap_gt(gt, label_values)
    return HyperspectralData(
        hsi=hsi,
        gt=remapped_gt,
        class_names=list(label_values.keys()),
        raw_label_values=label_values.copy(),
    )


def create_fewshot_masks(gt, train_num, seed):
    rng = np.random.default_rng(seed)
    train_gt = np.zeros_like(gt, dtype=np.int64)
    test_gt = np.zeros_like(gt, dtype=np.int64)
    class_num = int(gt.max())

    for label in range(1, class_num + 1):
        coords = np.argwhere(gt == label)
        rng.shuffle(coords)
        n_train = min(int(train_num), max(len(coords) // 2, 1))
        train_coords = coords[:n_train]
        test_coords = coords[n_train:]
        train_gt[train_coords[:, 0], train_coords[:, 1]] = label
        test_gt[test_coords[:, 0], test_coords[:, 1]] = label
    return train_gt, test_gt


class MarsPatchDataset(Dataset):
    def __init__(self, hsi, gt, patch_size, augment=False, dataset_cfg=None):
        self.hsi = hsi
        self.gt = gt
        self.patch_size = int(patch_size)
        self.augment = bool(augment)
        self.dataset_cfg = dataset_cfg or {}
        self.flip_augmentation = bool(self.dataset_cfg.get("flip_augmentation", False))
        self.radiation_augmentation = bool(self.dataset_cfg.get("radiation_augmentation", False))
        self.mixture_augmentation = bool(self.dataset_cfg.get("mixture_augmentation", False))
        self.ignored_labels = {0}

        pad = self.patch_size // 2
        rows, cols = np.nonzero(gt)
        self.indices = np.array(
            [(r, c) for r, c in zip(rows, cols) if pad <= r < hsi.shape[0] - pad and pad <= c < hsi.shape[1] - pad],
            dtype=np.int64,
        )
        self.labels = np.array([gt[r, c] for r, c in self.indices], dtype=np.int64)

    @staticmethod
    def flip(data, label):
        if np.random.random() > 0.5:
            data = np.fliplr(data)
            label = np.fliplr(label)
        if np.random.random() > 0.5:
            data = np.flipud(data)
            label = np.flipud(label)
        return data, label

    @staticmethod
    def radiation_noise(data, alpha_range=(0.9, 1.1), beta=1 / 18):
        alpha = np.random.uniform(*alpha_range)
        noise = np.random.normal(loc=0.0, scale=1.0, size=data.shape)
        return alpha * data + beta * noise

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row, col = self.indices[index]
        pad = self.patch_size // 2
        r1, c1 = row - pad, col - pad
        r2, c2 = r1 + self.patch_size, c1 + self.patch_size

        data = self.hsi[r1:r2, c1:c2]
        label_patch = self.gt[r1:r2, c1:c2]

        if self.augment and self.flip_augmentation and self.patch_size > 1 and np.random.random() < 0.5:
            data, label_patch = self.flip(data, label_patch)
        if self.augment and self.radiation_augmentation and np.random.random() < 0.5:
            data = self.radiation_noise(data)

        data = np.asarray(np.copy(data).transpose(2, 0, 1), dtype=np.float32)
        label = int(label_patch[pad, pad]) - 1
        return {
            "x": torch.from_numpy(data),
            "y": torch.tensor(label, dtype=torch.long),
            "sample_id": torch.tensor(index, dtype=torch.long),
        }


def create_datasets(config):
    dataset_cfg = config["dataset"]
    loaded = load_dataset(dataset_cfg)
    pad = int(dataset_cfg["patch_size"]) // 2
    padded_hsi = np.pad(loaded.hsi, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
    padded_gt = np.pad(loaded.gt, ((pad, pad), (pad, pad)), mode="constant")
    train_gt, test_gt = create_fewshot_masks(
        padded_gt,
        train_num=dataset_cfg["train_num"],
        seed=config["training"]["random_seed"],
    )
    train_dataset = MarsPatchDataset(
        padded_hsi,
        train_gt,
        patch_size=dataset_cfg["patch_size"],
        augment=True,
        dataset_cfg=dataset_cfg,
    )
    prototype_dataset = MarsPatchDataset(
        padded_hsi,
        train_gt,
        patch_size=dataset_cfg["patch_size"],
        augment=False,
        dataset_cfg=dataset_cfg,
    )
    test_dataset = MarsPatchDataset(
        padded_hsi,
        test_gt,
        patch_size=dataset_cfg["patch_size"],
        augment=False,
        dataset_cfg=dataset_cfg,
    )
    return loaded, train_dataset, prototype_dataset, test_dataset
