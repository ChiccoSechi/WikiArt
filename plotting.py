"""Plots: global style, training curves, confusion matrix, ROC, PR.

Call set_plot_style() once before plotting.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
)
from sklearn.preprocessing import label_binarize


def set_plot_style():
    """Apply the global matplotlib style used by all plots.

    Sets ``plt.rcParams`` (large, consistent fonts, light grid, 300-DPI saving
    with a tight bounding box, white background). Call it once before producing
    the plots; the effect is process-global.

    Returns:
        None.
    """
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "font.size": 15,
        "axes.titlesize": 20,
        "axes.titleweight": "bold",
        "axes.labelsize": 16,
        "axes.labelweight": "medium",
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
        "legend.title_fontsize": 13,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 1.0,
    })


def _class_colors(n):
    """Generate a list of distinct colors for the per-class curves.

    Args:
        n (int): number of colors requested (one per class).

    Returns:
        list: ``n`` colors from the ``tab10`` palette (if ``n <= 10``) or
        ``tab20``, cycled if ``n`` exceeds the palette size.
    """
    base = plt.cm.tab10.colors if n <= 10 else plt.cm.tab20.colors
    return [base[i % len(base)] for i in range(n)]


def plot_history(history, model_name, out_dir):
    """Plot and save the training curves: loss and accuracy per epoch.

    Produces a two-panel figure -- loss (train/val) and accuracy (balanced and
    standard, train/val) -- and saves it as ``history_<model_name>.png``.

    Args:
        history (dict): dictionary returned by :func:`engine.train_custom` /
            :func:`engine.finetune`, with the per-epoch lists.
        model_name (str): run name, used in the title and the file name.
        out_dir (str): destination folder (created if missing).

    Returns:
        None. Writes the PNG file to disk.
    """
    n = len(history["train_losses"])
    epochs = range(1, n + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(model_name, fontsize=20, fontweight="bold")

    # Loss
    ax1.plot(epochs, history["train_losses"], lw=2, color="#1f77b4", label="Train")
    ax1.plot(epochs, history["val_losses"], lw=2, color="#d62728", label="Val")
    ax1.set_title("Loss", pad=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(frameon=False)
    sns.despine(ax=ax1)

    # Accuracy (balanced + standard)
    ax2.plot(epochs, history["train_bal_accs"], lw=2, color="#1f77b4", label="Train Balanced")
    ax2.plot(epochs, history["val_bal_accs"], lw=2, color="#d62728", label="Val Balanced")
    ax2.plot(epochs, history["train_std_accs"], lw=2, color="#1f77b4", linestyle="--", label="Train Standard")
    ax2.plot(epochs, history["val_std_accs"], lw=2, color="#d62728", linestyle="--", label="Val Standard")
    ax2.set_title("Accuracy", pad=12)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)
    ax2.legend(frameon=False)
    sns.despine(ax=ax2)

    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f"{out_dir}/history_{model_name}.png")
    plt.show()
    plt.close(fig)


def plot_confusion_matrix_normalized(labels, predictions, model_name, genre_names, out_dir):
    """Plot and save the row-normalized confusion matrix.

    Each row (true class) is normalized to sum to 1, so the cells show the
    proportion of examples of that class predicted in each column. Saves
    ``confusion_matrix_normalized_<model_name>.png``.

    Args:
        labels (array-like): true labels.
        predictions (array-like): predicted labels.
        model_name (str): run name for the title and file name.
        genre_names (list[str]): class names for the axes.
        out_dir (str): destination folder (created if missing).

    Returns:
        None. Writes the PNG file to disk.
    """
    cm = confusion_matrix(labels, predictions, normalize="true")
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="rocket_r", vmin=0, vmax=1,
        linewidths=0.5, linecolor="white", square=True,
        xticklabels=genre_names, yticklabels=genre_names,
        annot_kws={"size": 12},
        cbar_kws={"label": "Proportion of true class", "shrink": 0.8}, ax=ax,
    )
    ax.set_title(f"Normalized Confusion Matrix - {model_name}", pad=18)
    ax.set_xlabel("Predicted", labelpad=12)
    ax.set_ylabel("True", labelpad=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.grid(False)
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f"{out_dir}/confusion_matrix_normalized_{model_name}.png")
    plt.show()
    plt.close(fig)


def plot_roc_curve(labels, probs, model_name, genre_names, out_dir):
    """Plot and save the one-vs-rest ROC curves, with per-class AUC and macro-average.

    Binarizes the labels and computes one ROC curve per class (with its AUC),
    plus the macro-average curve. Saves ``roc_curve_<model_name>.png``.

    Args:
        labels (array-like): true labels (class integers).
        probs (np.ndarray): predicted probabilities, shape ``(N, num_classes)``.
        model_name (str): run name for the title and file name.
        genre_names (list[str]): class names for the legend.
        out_dir (str): destination folder (created if missing).

    Returns:
        None. Writes the PNG file to disk.
    """
    n = len(genre_names)
    yb = label_binarize(labels, classes=np.arange(n))
    colors = _class_colors(n)

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n):
        fpr[i], tpr[i], _ = roc_curve(yb[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n
    macro = auc(all_fpr, mean_tpr)

    fig, ax = plt.subplots(figsize=(11, 8))
    for i in sorted(range(n), key=lambda k: roc_auc[k], reverse=True):
        ax.plot(fpr[i], tpr[i], lw=2, color=colors[i],
                label=f"{genre_names[i]} ({roc_auc[i]:.3f})")
    ax.plot(all_fpr, mean_tpr, color="black", lw=3.5, linestyle="--",
            label=f"Macro-average ({macro:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, linestyle=":")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves - {model_name}", pad=16)
    ax.legend(title="Class (AUC)", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    sns.despine(ax=ax)
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f"{out_dir}/roc_curve_{model_name}.png")
    plt.show()
    plt.close(fig)


def plot_precision_recall(labels, probs, model_name, genre_names, out_dir):
    """Plot and save the one-vs-rest precision-recall curves, with per-class AP.

    Computes a precision-recall curve per class with its Average Precision (AP);
    the mean macro-AP is reported in the title. Saves
    ``precision_recall_<model_name>.png``.

    Args:
        labels (array-like): true labels (class integers).
        probs (np.ndarray): predicted probabilities, shape ``(N, num_classes)``.
        model_name (str): run name for the title and file name.
        genre_names (list[str]): class names for the legend.
        out_dir (str): destination folder (created if missing).

    Returns:
        None. Writes the PNG file to disk.
    """
    n = len(genre_names)
    yb = label_binarize(labels, classes=np.arange(n))
    colors = _class_colors(n)

    curves, aps = [], []
    for i in range(n):
        p, r, _ = precision_recall_curve(yb[:, i], probs[:, i])
        ap = average_precision_score(yb[:, i], probs[:, i])
        curves.append((i, r, p, ap))
        aps.append(ap)
    macro_ap = float(np.mean(aps))

    fig, ax = plt.subplots(figsize=(11, 8))
    for i, r, p, ap in sorted(curves, key=lambda t: t[3], reverse=True):
        ax.plot(r, p, lw=2, color=colors[i], label=f"{genre_names[i]} ({ap:.3f})")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision–Recall Curves - {model_name}\nMacro AP = {macro_ap:.3f}", pad=16)
    ax.legend(title="Class (AP)", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    sns.despine(ax=ax)
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f"{out_dir}/precision_recall_{model_name}.png")
    plt.show()
    plt.close(fig)
