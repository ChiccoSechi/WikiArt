"""Test-set evaluation: inference, metrics, diagnostic plots."""
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    cohen_kappa_score, classification_report,
)

import utils
import plotting


def evaluate(model, loader, device):
    """Run inference over a whole DataLoader (without gradient computation).

    Args:
        model: PyTorch model (will be put in eval()).
        loader: DataLoader yielding (images, labels) pairs.
        device: device to run inference on.

    Returns:
        tuple of ``np.ndarray``: (labels, predictions, probs), where ``probs``
        has shape (N, num_classes) and is the softmax output.
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def test_model(run_name, model, loader, device, genre_names, model_dir):
    """Evaluate a trained model on the test set and produce diagnostic plots.

    Loads the best checkpoint ``best_{run_name}.pth`` from ``model_dir``, runs
    inference, prints standard/balanced accuracy, Cohen's kappa and the
    classification report, then saves the normalized confusion matrix, ROC and
    precision-recall curves to ``model_dir``.

    Args:
        run_name: run name (used for the checkpoint, titles and file names).
        model: model instance (weights are loaded from the checkpoint).
        loader: test-set DataLoader.
        device: device to evaluate on.
        genre_names: class names for labels and the report.
        model_dir: checkpoints folder and destination of the plots.

    Returns:
        dict with the scalar metrics: ``std_acc``, ``bal_acc``, ``kappa``.
    """
    print(f"\n===== {run_name} =====")
    model = utils.load_checkpoint(model, model_dir, run_name, device)

    labels, predictions, probs = evaluate(model, loader, device)

    std_acc = accuracy_score(labels, predictions)
    bal_acc = balanced_accuracy_score(labels, predictions)
    kappa = cohen_kappa_score(labels, predictions)
    print(f"Accuracy           : {std_acc:.4f}")
    print(f"Balanced Accuracy  : {bal_acc:.4f}")
    print(f"Cohen's Kappa      : {kappa:.4f}")
    print(classification_report(labels, predictions, target_names=genre_names))

    plotting.plot_confusion_matrix_normalized(labels, predictions, run_name, genre_names, model_dir)
    plotting.plot_roc_curve(labels, probs, run_name, genre_names, model_dir)
    plotting.plot_precision_recall(labels, probs, run_name, genre_names, model_dir)

    return {"std_acc": std_acc, "bal_acc": bal_acc, "kappa": kappa}
