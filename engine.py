"""Training and validation loops.

Shared per-epoch helpers (train_one_epoch, validate) and two distinct drivers:
- train_custom : custom CNNs (plain AdamW on all parameters, no AMP).
- finetune     : pretrained backbones (AMP + gradient accumulation + discriminative LRs).
"""
import gc
import os

import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from tqdm import tqdm

import config
import utils
from models import build_pretrained_model, build_optimizer


_HISTORY_KEYS = [
    "train_losses", "val_losses",
    "train_bal_accs", "val_bal_accs",
    "train_std_accs", "val_std_accs",
]


def _empty_history():
    """Initialize the training history dictionary.

    Returns:
        dict[str, list]: an empty list for each key in ``_HISTORY_KEYS``
        (train/val loss and accuracy), to be filled per epoch.
    """
    return {k: [] for k in _HISTORY_KEYS}


def _append_history(history, train_metrics, val_metrics):
    """Append a single epoch's metrics to the history.

    Args:
        history (dict[str, list]): history to update in-place.
        train_metrics (tuple): ``(loss, balanced_acc, standard_acc)`` for training.
        val_metrics (tuple): ``(loss, balanced_acc, standard_acc)`` for validation.

    Returns:
        None. Mutates ``history`` in place.
    """
    train_loss, train_bal, train_std = train_metrics
    val_loss, val_bal, val_std = val_metrics
    for k, v in zip(
        _HISTORY_KEYS,
        [train_loss, val_loss, train_bal, val_bal, train_std, val_std],
    ):
        history[k].append(v)


# ---------------------------------------------------------------------------
# Per-epoch helpers
# ---------------------------------------------------------------------------
def train_one_epoch(
    model, loader, optimizer, criterion, device,
    scaler=None, accum_steps=1, amp=False,
):
    """Run a single training epoch and compute its metrics.

    Iterates over the whole ``loader`` doing forward, loss, backward and weight
    update. In AMP mode it uses fp16 ``autocast`` with ``GradScaler`` and
    gradient accumulation: the gradient is accumulated and the optimizer steps
    every ``accum_steps`` batches (and on the last batch), simulating an
    effective batch of ``batch_size * accum_steps``. Without AMP it steps once
    per batch.

    Args:
        model (torch.nn.Module): model to train (put in ``train()``).
        loader (DataLoader): train-set loader.
        optimizer (torch.optim.Optimizer): optimizer.
        criterion (Callable): loss function.
        device (torch.device): compute device.
        scaler (torch.amp.GradScaler | None): AMP scaler; required if
            ``amp=True``, ignored otherwise. Default: None.
        accum_steps (int): number of batches to accumulate the gradient over
            before a step (only with ``amp=True``). Default: 1.
        amp (bool): enable mixed precision + gradient accumulation. Default: False.

    Returns:
        tuple[float, float, float]: ``(epoch_loss, balanced_accuracy,
        standard_accuracy)`` computed over the whole training epoch.
    """
    model.train()
    running_loss = 0.0
    all_labels, all_preds = [], []
    optimizer.zero_grad(set_to_none=True)

    # Accumulation group sizes: full groups have `accum_steps` micro-batches,
    # the last one (if len(loader) is not a multiple) has `remainder`. Dividing
    # the loss by its *own* group size ensures the accumulated gradient is the
    # mean of the micro-batches even for the partial group.
    num_batches = len(loader)
    remainder = num_batches % accum_steps
    full_count = num_batches - remainder

    for i, (images, labels) in enumerate(tqdm(loader, desc="Train", leave=True)):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if amp:
            group_size = accum_steps if i < full_count else remainder
            with torch.autocast("cuda", dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, labels) / group_size
            scaler.scale(loss).backward()
            if (i + 1) % accum_steps == 0 or (i + 1) == num_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item() * group_size
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item()

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())

    epoch_loss = running_loss / len(loader)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    std_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, bal_acc, std_acc


def validate(model, loader, criterion, device):
    """Evaluate the model on a loader for one epoch, without updating weights.

    Puts the model in ``eval()`` and disables gradient computation
    (``torch.no_grad``); no augmentation, no AMP. Used at the end of each epoch
    on the validation set to monitor loss/accuracy and pick the best checkpoint.

    Args:
        model (torch.nn.Module): model to evaluate.
        loader (DataLoader): validation-set loader.
        criterion (Callable): loss function (same as training).
        device (torch.device): compute device.

    Returns:
        tuple[float, float, float]: ``(epoch_loss, balanced_accuracy,
        standard_accuracy)`` on the validation set.
    """
    model.eval()
    running_loss = 0.0
    all_labels, all_preds = [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Val", leave=True):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())

    epoch_loss = running_loss / len(loader)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    std_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, bal_acc, std_acc


# ---------------------------------------------------------------------------
# Driver: custom CNNs
# ---------------------------------------------------------------------------
def train_custom(
    model_name, model, train_loader, val_loader, criterion, device,
    epochs=config.NUM_EPOCHS, lr=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY, out_dir=config.CUSTOM_MODELS_DIR,
):
    """Train a custom CNN for N epochs and save the best checkpoint.

    Uses an AdamW optimizer over all parameters and a ``CosineAnnealingLR``
    scheduler over the whole training (no AMP, no gradient accumulation). Each
    epoch runs training + validation, records the metrics and saves the weights
    to ``<out_dir>/best_<model_name>.pth`` whenever the validation loss improves.

    Args:
        model_name (str): model name, used for the checkpoint file.
        model (torch.nn.Module): model to train.
        train_loader, val_loader (DataLoader): train and validation loaders.
        criterion (Callable): loss function.
        device (torch.device): compute device.
        epochs (int): number of epochs. Default: ``config.NUM_EPOCHS``.
        lr (float): AdamW learning rate. Default: ``config.LEARNING_RATE``.
        weight_decay (float): AdamW weight decay. Default: ``config.WEIGHT_DECAY``.
        out_dir (str): checkpoints folder. Default: ``config.CUSTOM_MODELS_DIR``.

    Returns:
        dict: history with the per-epoch lists -- keys ``train_losses``,
        ``val_losses``, ``train_bal_accs``, ``val_bal_accs``, ``train_std_accs``,
        ``val_std_accs``.
    """
    os.makedirs(out_dir, exist_ok=True)
    print(f"=== Training custom: {model_name} ===")
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=config.ETA_MIN
    )

    history = _empty_history()
    best_val_loss = float("inf")

    for epoch in range(epochs):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = validate(model, val_loader, criterion, device)
        _append_history(history, train_metrics, val_metrics)

        train_loss, train_bal, train_std = train_metrics
        val_loss, val_bal, val_std = val_metrics
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train L {train_loss:.4f} Bal {train_bal:.4f} Acc {train_std:.4f} | "
            f"Val L {val_loss:.4f} Bal {val_bal:.4f} Acc {val_std:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            utils.save_checkpoint(model, out_dir, model_name)
            print(f"  -> new best best_{model_name}.pth (val loss {val_loss:.4f})")

        scheduler.step()

    return history


# ---------------------------------------------------------------------------
# Driver: pretrained backbone (fine-tuning)
# ---------------------------------------------------------------------------
def finetune(
    name, mode, train_loader, val_loader, criterion, device,
    epochs=config.FT_EPOCHS, accum_steps=config.ACCUM_STEPS,
    out_dir=config.FINETUNED_MODELS_DIR,
):
    """Fine-tune a pretrained backbone and save the best checkpoint.

    Builds the model (:func:`models.build_pretrained_model`), picks the
    optimizer based on the mode (:func:`models.build_optimizer`: head only in
    feature_extraction, discriminative LRs in full) and trains with AMP (fp16) +
    gradient accumulation and a ``CosineAnnealingLR`` scheduler. For
    ``convnext_tiny`` in ``full`` mode it enables gradient checkpointing to
    reduce memory. At the end it frees the model/optimizer and empties the CUDA
    cache.

    Args:
        name (str): backbone, one of ``alexnet``, ``resnet50``, ``seresnet50``,
            ``convnext_tiny``.
        mode (str): ``feature_extraction`` (frozen backbone, trains only the
            head) or ``full`` (all trainable).
        train_loader, val_loader (DataLoader): train and validation loaders
            (with ImageNet normalization).
        criterion (Callable): loss function.
        device (torch.device): compute device.
        epochs (int): number of epochs. Default: ``config.FT_EPOCHS``.
        accum_steps (int): gradient accumulation steps; the effective batch is
            ``loader_batch * accum_steps``. Default: ``config.ACCUM_STEPS``.
        out_dir (str): checkpoints folder. Default: ``config.FINETUNED_MODELS_DIR``.

    Returns:
        dict: history with the same keys as :func:`train_custom`. The checkpoint
        is saved to ``<out_dir>/best_<name>_<mode>.pth``.
    """
    run = f"{name}_{mode}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"=== Fine-tuning: {run} ===")

    model = build_pretrained_model(name, num_classes=config.NUM_CLASSES, mode=mode).to(device)
    # Grad checkpointing only in 'full': in feature_extraction the backbone is
    # frozen, so recomputing the forward in the backward would be pointless.
    if name == "convnext_tiny" and mode == "full":
        model.features.set_grad_checkpointing(True)

    optimizer = build_optimizer(model, mode)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=config.ETA_MIN
    )
    scaler = torch.amp.GradScaler("cuda")

    history = _empty_history()
    best_val_loss = float("inf")

    for epoch in range(epochs):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            scaler=scaler, accum_steps=accum_steps, amp=True,
        )
        val_metrics = validate(model, val_loader, criterion, device)
        _append_history(history, train_metrics, val_metrics)

        train_loss, train_bal, train_std = train_metrics
        val_loss, val_bal, val_std = val_metrics
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train L {train_loss:.4f} Bal {train_bal:.4f} Acc {train_std:.4f} | "
            f"Val L {val_loss:.4f} Bal {val_bal:.4f} Acc {val_std:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            utils.save_checkpoint(model, out_dir, run)
            print(f"  -> new best best_{run}.pth (val loss {val_loss:.4f})")

        scheduler.step()

    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return history
