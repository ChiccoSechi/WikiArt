"""Cross-cutting utilities: reproducibility, loss weights, checkpoints."""
import os
import random
from collections import Counter

import numpy as np
import torch

import config


def set_seed(seed=config.SEED):
    """Seed the pseudo-random generators to make runs reproducible.

    Sets the seeds of ``random`` (stdlib), ``numpy`` and ``torch`` (CPU and all
    GPUs). Call it at the start, before building models and DataLoaders, so that
    weight initialization, shuffling and data augmentation are repeatable.

    Args:
        seed (int): the seed value. Default: ``config.SEED``.

    Returns:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_class_weights(genre_labels, num_classes=config.NUM_CLASSES, device=None):
    """Compute inverse-frequency per-class weights, normalized to sum to 1.

    Used to counteract genre imbalance: rare classes get a larger weight. The
    weight of class ``i`` is proportional to ``1 / count(i)``, then the whole
    vector is normalized to sum to 1.

    Args:
        genre_labels (Iterable[int]): genre indices of the train split
            (e.g. ``train_ds["genre"]``, the raw dataset before transforms).
        num_classes (int): total number of classes. Default: ``config.NUM_CLASSES``.
        device (torch.device | None): if given, the resulting tensor is moved to
            this device. Default: None (stays on CPU).

    Returns:
        torch.FloatTensor: a tensor of shape ``(num_classes,)`` with the weights.
    """
    counts = Counter(genre_labels)
    class_counts = torch.tensor(
        [counts[i] for i in range(num_classes)], dtype=torch.float
    )
    weights = 1.0 / class_counts
    weights = weights / weights.sum()
    if device is not None:
        weights = weights.to(device)
    return weights


def build_criterion(genre_labels, device):
    """Build the classification loss used by all models.

    A CrossEntropyLoss weighted with the inverse-frequency weights
    (:func:`compute_class_weights`) and with label smoothing equal to
    ``config.LABEL_SMOOTHING``, to mitigate class imbalance and overconfidence.

    Args:
        genre_labels (Iterable[int]): genre indices of the train split, used to
            compute the class weights.
        device (torch.device): device to place the weights on (must match that
            of the model and the batches).

    Returns:
        torch.nn.CrossEntropyLoss: criterion ready to use in training/validation.
    """
    import torch.nn as nn

    weights = compute_class_weights(genre_labels, config.NUM_CLASSES, device)
    return nn.CrossEntropyLoss(weight=weights, label_smoothing=config.LABEL_SMOOTHING)


def checkpoint_path(model_dir, run_name):
    """Compose the checkpoint path following the project convention.

    Centralizes the naming rule ``best_<run_name>.pth`` so that saving and
    loading stay consistent between training (:mod:`engine`) and testing
    (:mod:`evaluation`).

    Args:
        model_dir (str): checkpoints folder (e.g. ``custom_models`` or
            ``finetuned_models``).
        run_name (str): run name (e.g. ``cnn_residual`` or ``resnet50_full``).

    Returns:
        str: the path ``<model_dir>/best_<run_name>.pth``.
    """
    return os.path.join(model_dir, f"best_{run_name}.pth")


def save_checkpoint(model, model_dir, run_name):
    """Save the model weights to disk (the ``state_dict`` only).

    Creates ``model_dir`` if it does not exist. Saves only the weights (not the
    whole model object), which must be reloaded into an instance built with the
    same architecture.

    Args:
        model (torch.nn.Module): model to serialize.
        model_dir (str): destination folder.
        run_name (str): run name (defines the file name).

    Returns:
        str: the path of the written ``.pth`` file.
    """
    os.makedirs(model_dir, exist_ok=True)
    path = checkpoint_path(model_dir, run_name)
    torch.save(model.state_dict(), path)
    return path


def load_checkpoint(model, model_dir, run_name, device):
    """Load saved weights into a model and move it to the given device.

    Reads ``<model_dir>/best_<run_name>.pth`` and copies its ``state_dict`` into
    the given model (which must have a compatible architecture). Loading uses
    ``map_location=device`` so it also works when loading GPU-saved weights on
    CPU (and vice versa).

    Args:
        model (torch.nn.Module): instance with the same architecture as the checkpoint.
        model_dir (str): checkpoints folder.
        run_name (str): run name to load.
        device (torch.device): device to place the model on.

    Returns:
        torch.nn.Module: the same ``model``, with weights loaded and on ``device``.

    Raises:
        FileNotFoundError: if the checkpoint does not exist (model not trained yet).
    """
    path = checkpoint_path(model_dir, run_name)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device)
