# MarsVTP

This repository contains the training and inference code for MarsVTP on the HyMarsHolden, NiliFossae, and Utopia hyperspectral datasets. It includes the three trained final checkpoints, class attributes, MICA reference spectra, and wavelength arrays required by the model.

## Setup

Install the supplied environment dependencies from `requirements.txt`. The pinned PyTorch and torchvision builds use CUDA 12.1; install them with a compatible PyTorch package index if your package manager cannot find the `+cu121` builds.

Place the dataset files in `datasets/`:

| Dataset | Image | Labels |
| --- | --- | --- |
| HyMarsHolden | `holden.mat` | `holden_gt.mat` |
| NiliFossae | `NiliFossae.mat` | `NiliFossae_gt.mat` |
| Utopia | `Utopia.mat` | `Utopia_gt.mat` |

For training, place the CLIP text encoder checkpoint at `pretrained/ViT-L-14.pt`. The dataset images, labels, and CLIP checkpoint are not included here. The dataset and checkpoint locations can be changed in `configs/*.json`. The default training device is `cuda:0`; change `training.device` in the selected config when needed.

## Train

Run `python train.py` after choosing `DATASET_NAME` in `train.py`, or run a config directly:

```bash
python -m training.training --config configs/nili_fossae.json
```

Training outputs are written under `Results/<dataset>/`. The supplied final checkpoints are in `Results/Checkpoints/`.

## Test

Run `python inference.py` after choosing `DATASET_NAME` in `inference.py`, or run a config directly:

```bash
python -m prediction.infer --config configs/nili_fossae.json
```

Inference uses the matching checkpoint from `Results/Checkpoints/` by default. To test another checkpoint, pass `--checkpoint PATH` to `prediction.infer` or set `CHECKPOINT_PATH` in `inference.py`.
