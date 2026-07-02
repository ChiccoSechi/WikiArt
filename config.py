"""Centralized configuration: paths, hyperparameters, constants.

A single place to edit when changing an experiment.
"""
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATASET_DIR = "./wikiart_dataset"
CUSTOM_MODELS_DIR = "custom_models"
FINETUNED_MODELS_DIR = "finetuned_models"

# ---------------------------------------------------------------------------
# Reproducibility / dataset
# ---------------------------------------------------------------------------
SEED = 21
NUM_CLASSES = 10

# ---------------------------------------------------------------------------
# Training (custom models)
# ---------------------------------------------------------------------------
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 128
NUM_WORKERS = 16
ETA_MIN = 1e-6              # CosineAnnealingLR minimum

# ---------------------------------------------------------------------------
# Fine-tuning (pretrained backbones)
# ---------------------------------------------------------------------------
FT_EPOCHS = 20
MICRO_BATCH = 128          # physical DataLoader batch size
ACCUM_STEPS = 1            # effective batch = MICRO_BATCH * ACCUM_STEPS
HEAD_LR = 1e-3             # learning rate of the head (classifier)
BACKBONE_LR = 1e-4         # learning rate of the backbone (mode='full')

# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
LABEL_SMOOTHING = 0.1

# ---------------------------------------------------------------------------
# ImageNet normalization (pretrained models only)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ---------------------------------------------------------------------------
# Canonical ImageNet-1k weight tags for timm
# ---------------------------------------------------------------------------
PRETRAINED_WEIGHTS = {
    "resnet50":      "resnet50.tv_in1k",
    "seresnet50":    "seresnet50.ra2_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",   # pure 1k (no in22k)
}

# ---------------------------------------------------------------------------
# Catalogs of available models
# ---------------------------------------------------------------------------
CUSTOM_MODELS = ["cnn_classic", "cnn_residual", "cnn_attention"]
PRETRAINED_BACKBONES = ["alexnet", "resnet50", "seresnet50", "convnext_tiny"]
FINETUNE_MODES = ["feature_extraction", "full"]


def get_device():
    """Return the CUDA device to use for models and tensors.

    A CUDA GPU is mandatory: if none is available the function raises instead of
    silently falling back to CPU (which would be prohibitively slow and use a
    CPU-only code path that is not supported here).

    Returns:
        torch.device: ``cuda``.

    Raises:
        RuntimeError: if ``torch.cuda.is_available()`` is False.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is mandatory but none was found "
            "(torch.cuda.is_available() is False)."
        )
    return torch.device("cuda")
