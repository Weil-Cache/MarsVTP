from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent

# PyCharm dataset switch:
# "HyMarsHolden", "NiliFossae", or "Utopia"
DATASET_NAME = "NiliFossae"

# Set to None to use Results/Checkpoints/<dataset>_final.pth.
CHECKPOINT_PATH = None

# Save t-SNE visualization of inference class features.
VISUALIZE_TSNE = False
TSNE_MAX_SAMPLES = 3000


CONFIGS = {
    "HyMarsHolden": PROJECT_ROOT / "configs" / "hymars_holden.json",
    "NiliFossae": PROJECT_ROOT / "configs" / "nili_fossae.json",
    "Utopia": PROJECT_ROOT / "configs" / "utopia_planitia.json",
}


def selected_config():
    if DATASET_NAME not in CONFIGS:
        valid_names = ", ".join(CONFIGS)
        raise ValueError(f"Unknown DATASET_NAME '{DATASET_NAME}'. Valid values: {valid_names}")
    return CONFIGS[DATASET_NAME]


def main():
    from prediction.infer import main as infer_main

    sys.argv = ["prediction.infer", "--config", str(selected_config())]
    if CHECKPOINT_PATH:
        sys.argv.extend(["--checkpoint", str(CHECKPOINT_PATH)])
    if VISUALIZE_TSNE:
        sys.argv.extend(["--tsne", "--tsne-max-samples", str(TSNE_MAX_SAMPLES)])
    infer_main()


if __name__ == "__main__":
    main()
