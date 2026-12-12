from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent

# PyCharm dataset switch:
# "HyMarsHolden", "NiliFossae", or "Utopia"
DATASET_NAME = "NiliFossae"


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
    from training.training import main as train_main

    sys.argv = ["training.training", "--config", str(selected_config())]
    train_main()


if __name__ == "__main__":
    main()
