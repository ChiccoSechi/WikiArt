"""Image retrieval over trained checkpoints: feature extraction, metrics, plots.

Descriptor = output of ``model.features``. Custom CNNs come out as a 4D feature
map and are global-average-pooled to a vector; pretrained backbones already
come out as a vector. Cosine similarity (an L2-normalized dot product) ranks the
gallery for each query, and the genre label decides whether a hit is relevant.

Three entry points used by the CLI (:mod:`main`):
    * :func:`run_retrieval` - gallery = train, query = val; prints Precision@k
      and mAP for every requested model (nothing is saved).
    * :func:`save_embeddings` - gallery = train + val, query = test; extracts
      the descriptors, prints the same metrics and saves them under
      ``retrieval_db/`` as ``<model>.npz`` (features, labels, genre names).
    * :func:`plot_embedding_clusters` - projects the saved gallery descriptors
      to 2D with t-SNE and saves one genre-colored scatter per model.

Both extraction drivers share the same per-model loop
(:func:`_extract_and_score`), so gallery/query composition is the only
difference between them. Reuses :mod:`config`, :mod:`data` and :mod:`utils` so
preprocessing, checkpoint naming and device handling stay identical to the
training pipeline.
"""
import os
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import concatenate_datasets
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
import data
import utils
from models import build_custom_model, build_pretrained_model

# Number of nearest neighbours considered for Precision@k / mAP.
TOP_K = 10
# Where :func:`save_embeddings` writes the extracted descriptors.
RETRIEVAL_DB_DIR = "retrieval_db"
# Queries scored per BLAS block in :func:`compute_retrieval_metrics`; bounds
# the similarity-matrix memory to ``chunk * gallery_size`` floats.
METRIC_CHUNK = 512
# Gallery points projected by t-SNE in :func:`plot_embedding_clusters`.
TSNE_SAMPLE_SIZE = 5000


# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def build_model_catalog():
    """Map every trainable run name to how to rebuild it and load its weights.

    Names follow the rest of the CLI: custom models keep their plain name
    (``cnn_classic``), pretrained ones are ``<backbone>_<mode>``
    (``resnet50_full``, ``convnext_tiny_feature_extraction``, ...), matching the
    ``best_<name>.pth`` checkpoints produced by training. The result is cached,
    so :mod:`main` and the entry points here always share the same enumeration.

    Returns:
        dict: ``name -> spec`` where ``spec`` holds ``build`` (zero-arg callable
        returning the untrained architecture), ``model_dir`` (folder with
        ``best_<name>.pth``) and ``needs_normalization`` (True for pretrained
        backbones, which expect ImageNet mean/std; False for custom CNNs, which
        were trained on inputs in [0, 1]).
    """
    catalog = {}
    for name in config.CUSTOM_MODELS:
        catalog[name] = {
            "build": (lambda n=name: build_custom_model(n)),
            "model_dir": config.CUSTOM_MODELS_DIR,
            "needs_normalization": False,
        }
    for backbone in config.PRETRAINED_BACKBONES:
        for mode in config.FINETUNE_MODES:
            run = f"{backbone}_{mode}"
            catalog[run] = {
                "build": (lambda b=backbone, m=mode:
                          build_pretrained_model(b, mode=m, pretrained=False)),
                "model_dir": config.FINETUNED_MODELS_DIR,
                "needs_normalization": True,
            }
    return catalog


def _resolve_available(names, catalog):
    """Keep only the requested models whose checkpoint file exists on disk.

    Lets ``--models all`` work even when not every model has been trained yet:
    missing checkpoints are reported and skipped instead of raising. Callers
    are responsible for failing when *nothing* is available.
    """
    available = []
    for name in names:
        spec = catalog[name]
        path = utils.checkpoint_path(spec["model_dir"], name)
        if os.path.isfile(path):
            available.append(name)
        else:
            print(f"[skip] {name}: checkpoint not found ({path})")
    return available


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _build_eval_dataloader(dataset, needs_normalization, batch_size, num_workers):
    """Deterministic DataLoader (no augmentation, no shuffle) for descriptors.

    Reuses the *eval* transform from :func:`data.build_transforms` (resize +
    center crop, plus ImageNet normalization only when the model needs it) and
    the shared :func:`data._with_transform` / :func:`data.collate_fn`, so the
    preprocessing contract stays identical to test-time evaluation.
    """
    eval_tf = data.build_transforms(normalize=needs_normalization)[1]
    transformed = data._with_transform(dataset, eval_tf)
    return DataLoader(
        transformed, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=data.collate_fn,
    )


@torch.no_grad()
def extract_features(model, dataloader, device, description):
    """Turn a whole split into a feature matrix ``(N, dim)`` plus labels ``(N,)``.

    Custom models leave ``.features`` as a 4D feature map and get global average
    pooled to a vector; pretrained backbones already come out as a 2D vector and
    are left untouched.

    Args:
        model: model in eval() exposing ``.features``.
        dataloader: deterministic loader yielding ``(images, labels)``.
        device: device to run inference on.
        description: tqdm progress-bar label.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(features, labels)``.
    """
    all_features, all_labels = [], []
    for images, labels in tqdm(dataloader, desc=description, leave=True):
        features = model.features(images.to(device))
        if features.dim() == 4:                                   # (B, C, H, W) -> (B, C)
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
        all_features.append(features.cpu().numpy())
        all_labels.append(labels.numpy() if torch.is_tensor(labels) else np.asarray(labels))
    return np.concatenate(all_features), np.concatenate(all_labels)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def l2_normalize(matrix, eps=1e-8):
    """Normalize each row to unit length so a dot product equals cosine similarity."""
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + eps)


def compute_retrieval_metrics(query_features, query_labels,
                              gallery_features, gallery_labels, k,
                              chunk_size=METRIC_CHUNK):
    """Precision@k and mAP over the whole query set, using the genre as relevance.

    Queries are scored in blocks: one ``(chunk, gallery)`` similarity matrix per
    BLAS call instead of a Python loop per query, with the block size bounding
    memory. ``k`` is clamped to the gallery size, so an oversized ``--top-k``
    degrades gracefully instead of raising. Average Precision follows the
    standard AP@k definition - the per-query denominator is
    ``min(k, relevant items in the gallery)`` - so a lucky first hit alone
    cannot score 1.0 and the reported mAP is comparable across galleries.

    Args:
        query_features, query_labels: query descriptors ``(Q, D)`` and genres ``(Q,)``.
        gallery_features, gallery_labels: gallery descriptors ``(G, D)`` and genres ``(G,)``.
        k (int): neighbours to retrieve per query (clamped to ``G``).
        chunk_size (int): queries scored per block. Default: ``METRIC_CHUNK``.

    Returns:
        tuple[float, float]: ``(mean Precision@k, mAP@k)``.
    """
    queries = l2_normalize(query_features.astype(np.float32))
    gallery = l2_normalize(gallery_features.astype(np.float32))
    k = min(k, gallery.shape[0])

    # Relevant items per class, for the standard AP@k denominator min(k, R).
    class_counts = np.bincount(gallery_labels, minlength=config.NUM_CLASSES)
    ranks = np.arange(1, k + 1)

    precision_blocks, ap_blocks = [], []
    for start in range(0, queries.shape[0], chunk_size):
        block = queries[start:start + chunk_size]                 # (B, D)
        block_labels = query_labels[start:start + chunk_size]     # (B,)
        similarities = block @ gallery.T                          # (B, G) in one BLAS call

        top_k = np.argpartition(-similarities, k - 1, axis=1)[:, :k]     # k best, unordered
        rows = np.arange(block.shape[0])[:, None]
        order = np.argsort(-similarities[rows, top_k], axis=1)            # order within top-k
        top_k = top_k[rows, order]

        is_correct = gallery_labels[top_k] == block_labels[:, None]       # (B, k)
        precision_blocks.append(is_correct.mean(axis=1))                  # Precision@k

        cumulative_hits = np.cumsum(is_correct, axis=1)
        relevant = np.minimum(k, class_counts[block_labels])              # min(k, R) per query
        ap = ((cumulative_hits / ranks) * is_correct).sum(axis=1) / np.maximum(relevant, 1)
        ap_blocks.append(ap)

    return (float(np.concatenate(precision_blocks).mean()),
            float(np.concatenate(ap_blocks).mean()))


# ---------------------------------------------------------------------------
# Shared extraction driver
# ---------------------------------------------------------------------------
def _extract_and_score(names, device, gallery_ds, query_ds,
                       gallery_desc, query_desc,
                       batch_size, num_workers, top_k, per_model=None):
    """Per-model loop shared by :func:`run_retrieval` and :func:`save_embeddings`.

    For each requested model with a checkpoint on disk: load the weights,
    extract the gallery and query descriptors, compute Precision@k / mAP and
    free the GPU memory. The two public entry points differ only in which
    datasets they pass and in what they do with the arrays.

    Args:
        names (list[str]): model names to process (already expanded from ``all``).
        device (torch.device): device for inference.
        gallery_ds, query_ds (datasets.Dataset): raw splits to embed.
        gallery_desc, query_desc (str): tqdm labels for the two extractions.
        batch_size (int): DataLoader batch size.
        num_workers (int): data-loading workers per loader.
        top_k (int): neighbours considered for Precision@k / mAP.
        per_model (Callable | None): optional callback
            ``(name, gallery_features, gallery_labels, query_features,
            query_labels) -> None`` invoked before the arrays are released
            (used by :func:`save_embeddings` to write the ``.npz``).

    Returns:
        list[dict]: one row per evaluated model with ``model``, ``feature_dim``,
        ``precision_at_k`` and ``mAP``.

    Raises:
        SystemExit: if none of the requested models has a checkpoint on disk,
            so scripted callers see a non-zero exit code instead of a no-op.
    """
    catalog = build_model_catalog()
    names = _resolve_available(names, catalog)
    if not names:
        raise SystemExit("No checkpoints found for the requested models.")

    results = []
    for name in names:
        spec = catalog[name]
        print(f"\n=== {name} ===")
        model = utils.load_checkpoint(spec["build"](), spec["model_dir"], name, device)
        model.eval()
        nrm = spec["needs_normalization"]

        gallery_features, gallery_labels = extract_features(
            model, _build_eval_dataloader(gallery_ds, nrm, batch_size, num_workers),
            device, gallery_desc)
        query_features, query_labels = extract_features(
            model, _build_eval_dataloader(query_ds, nrm, batch_size, num_workers),
            device, query_desc)

        p_at_k, m_ap = compute_retrieval_metrics(
            query_features, query_labels, gallery_features, gallery_labels, top_k)
        print(f"  P@{top_k} = {p_at_k:.4f}   mAP = {m_ap:.4f}   (dim {gallery_features.shape[1]})")

        if per_model is not None:
            per_model(name, gallery_features, gallery_labels, query_features, query_labels)

        results.append({"model": name, "feature_dim": gallery_features.shape[1],
                        "precision_at_k": p_at_k, "mAP": m_ap})

        del model, gallery_features, gallery_labels, query_features, query_labels
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# CLI entry points
# ---------------------------------------------------------------------------
def run_retrieval(names, device, batch_size=config.BATCH_SIZE,
                  num_workers=config.NUM_WORKERS, top_k=TOP_K):
    """Report image-retrieval metrics for each model: gallery = train, query = val.

    Prints Precision@k / mAP per model and ends with a table sorted by mAP.
    Nothing is saved.

    Args:
        names (list[str]): model names to evaluate (already expanded from ``all``).
        device (torch.device): device for inference.
        batch_size (int): DataLoader batch size.
        num_workers (int): data-loading workers per loader.
        top_k (int): neighbours considered for Precision@k / mAP.

    Returns:
        list[dict]: one row per evaluated model, sorted by mAP descending.
    """
    train_ds, val_ds, _ = data.load_splits()
    results = _extract_and_score(
        names, device, train_ds, val_ds, "gallery (train)", "query (val)",
        batch_size, num_workers, top_k)

    results.sort(key=lambda row: row["mAP"], reverse=True)
    print(f"\n{'model':33s} {'dim':>5s} {'P@' + str(top_k):>8s} {'mAP':>8s}")
    print("-" * 52)
    for row in results:
        print(f"{row['model']:33s} {row['feature_dim']:5d} "
              f"{row['precision_at_k']:8.4f} {row['mAP']:8.4f}")
    return results


def save_embeddings(names, device, batch_size=config.BATCH_SIZE,
                    num_workers=config.NUM_WORKERS, top_k=TOP_K,
                    out_dir=RETRIEVAL_DB_DIR):
    """Extract and save the retrieval descriptors: gallery = train + val, query = test.

    For each requested model, saves ``<out_dir>/<name>.npz`` containing
    ``gallery_features``, ``gallery_labels``, ``query_features``,
    ``query_labels`` and ``genre_names`` (so downstream consumers such as
    :func:`plot_embedding_clusters` are self-contained), and prints
    Precision@k / mAP on the test query.

    Args:
        names (list[str]): model names to process (already expanded from ``all``).
        device (torch.device): device for inference.
        batch_size (int): DataLoader batch size.
        num_workers (int): data-loading workers per loader.
        top_k (int): neighbours considered for the reported Precision@k / mAP.
        out_dir (str): destination folder for the ``.npz`` files.

    Returns:
        list[str]: paths of the ``.npz`` files written.
    """
    os.makedirs(out_dir, exist_ok=True)
    train_ds, val_ds, test_ds = data.load_splits()
    genre_names = np.array(data.get_genre_names(train_ds))
    gallery_dataset = concatenate_datasets([train_ds, val_ds])   # gallery = everything known

    saved_paths = []

    def _save(name, gallery_features, gallery_labels, query_features, query_labels):
        path = os.path.join(out_dir, f"{name}.npz")
        np.savez_compressed(path,
                            gallery_features=gallery_features, gallery_labels=gallery_labels,
                            query_features=query_features, query_labels=query_labels,
                            genre_names=genre_names)
        print(f"  saved: {path}")
        saved_paths.append(path)

    _extract_and_score(
        names, device, gallery_dataset, test_ds, "gallery (train+val)", "query (test)",
        batch_size, num_workers, top_k, per_model=_save)
    return saved_paths


def plot_embedding_clusters(names, db_dir=RETRIEVAL_DB_DIR,
                            sample_size=TSNE_SAMPLE_SIZE, seed=config.SEED):
    """Project the saved gallery descriptors to 2D with t-SNE, colored by genre.

    Reads ``<db_dir>/<name>.npz`` written by :func:`save_embeddings` (models
    without a saved file are skipped with a warning - no re-extraction happens
    here, so no GPU or dataset is needed). The gallery is subsampled to
    ``sample_size`` points before t-SNE, which is O(N^2)-ish and would take
    hours on the full train+val set. One scatter per model is saved as
    ``<db_dir>/clusters_<name>.png``.

    Args:
        names (list[str]): model names whose embeddings to plot.
        db_dir (str): folder holding the ``.npz`` files.
        sample_size (int): max gallery points fed to t-SNE.
        seed (int): seed for the subsample and the t-SNE initialization.

    Returns:
        list[str]: paths of the ``.png`` files written.

    Raises:
        SystemExit: if none of the requested models has saved embeddings.
    """
    written = []
    for name in names:
        path = os.path.join(db_dir, f"{name}.npz")
        if not os.path.isfile(path):
            print(f"[skip] {name}: embeddings not found ({path}) - run 'embeddings' first.")
            continue

        print(f"\n=== {name} ===")
        db = np.load(path)
        features, labels = db["gallery_features"], db["gallery_labels"]
        genre_names = ([str(g) for g in db["genre_names"]] if "genre_names" in db.files
                       else [f"class {i}" for i in range(int(labels.max()) + 1)])

        if features.shape[0] > sample_size:
            idx = np.random.default_rng(seed).choice(features.shape[0], sample_size, replace=False)
            features, labels = features[idx], labels[idx]

        print(f"  t-SNE on {features.shape[0]} points (dim {features.shape[1]})...")
        coords = TSNE(n_components=2, init="pca", random_state=seed).fit_transform(
            l2_normalize(features.astype(np.float32)))

        fig, ax = plt.subplots(figsize=(10, 8))
        for class_index, genre in enumerate(genre_names):
            mask = labels == class_index
            ax.scatter(coords[mask, 0], coords[mask, 1], s=6, alpha=0.6, label=genre)
        ax.set_title(f"{name} - gallery embeddings (t-SNE)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(markerscale=2.5, fontsize=9, loc="best")

        out_path = os.path.join(db_dir, f"clusters_{name}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved: {out_path}")
        written.append(out_path)

    if not written:
        raise SystemExit("No saved embeddings found for the requested models.")
    return written
