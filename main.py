"""CLI entry point for the WikiArt pipeline (genre classification).

Examples:
    python main.py download
    python main.py train-custom --models all
    python main.py train-custom --models cnn_residual cnn_attention --epochs 50 --batch 128
    python main.py test-custom --models all
    python main.py train-pretrained --backbones all --modes all --batch 128 --accum-steps 1
    python main.py train-pretrained --backbones resnet50 --modes full --epochs 30
    python main.py test-pretrained --backbones all --modes full
    python main.py retrieval --models all
    python main.py embeddings --models cnn_attention convnext_tiny_full
    python main.py plot-embeddings --models all
"""
import argparse
import gc

import torch

import config
import data
import engine
import evaluation
import plotting
import retrieval
import utils
from models import build_custom_model, build_pretrained_model


# ---------------------------------------------------------------------------
# Resolving the "all" arguments
# ---------------------------------------------------------------------------
def _resolve(values, catalog):
    """Normalize CLI values of a list of models/modes against the catalog.

    If the user passes ``all`` (or nothing) it expands to the whole catalog
    preserving its order; otherwise it validates that every requested value exists.

    Args:
        values (list[str] | None): values passed on the CLI (e.g. ``["resnet50"]``
            or ``["all"]``); None is equivalent to ``all``.
        catalog (list[str]): full list of allowed values.

    Returns:
        list[str]: the values to use (the whole catalog if it was ``all``).

    Raises:
        SystemExit: if any value is not present in the catalog.
    """
    if values is None or "all" in values:
        return list(catalog)
    unknown = [v for v in values if v not in catalog]
    if unknown:
        raise SystemExit(f"Invalid values {unknown}. Available: {catalog}")
    return values


def _setup_run():
    """Seed + device preamble shared by every command that runs a model.

    Returns:
        torch.device: the CUDA device to use.
    """
    utils.set_seed(config.SEED)
    device = config.get_device()
    print(f"Device: {device}")
    return device


def _prepare(normalize, batch_size):
    """Run the setup common to all train/test commands.

    Sets the seed, selects the device, loads the raw splits, builds the weighted
    loss and the genre names from the train split (before transforms), then
    creates the three DataLoaders with the requested normalization.

    Args:
        normalize (bool): True for pretrained models (ImageNet normalization),
            False for custom ones.
        batch_size (int): DataLoader batch size.

    Returns:
        tuple: ``(device, genre_names, criterion, train_loader, val_loader,
        test_loader)``.
    """
    device = _setup_run()

    train_ds, val_ds, test_ds = data.load_splits()
    genre_names = data.get_genre_names(train_ds)
    criterion = utils.build_criterion(train_ds["genre"], device)

    train_loader, val_loader, test_loader = data.build_dataloaders(
        train_ds, val_ds, test_ds, normalize=normalize, batch_size=batch_size
    )
    return device, genre_names, criterion, train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_download(args):
    """'download' command: download the dataset (or skip it if already present)."""
    data.download_dataset(force=args.force)


def cmd_train_custom(args):
    """'train-custom' command: train the requested custom CNNs and save the curves."""
    names = _resolve(args.models, config.CUSTOM_MODELS)
    device, _, criterion, train_loader, val_loader, _ = _prepare(
        normalize=False, batch_size=args.batch
    )
    plotting.set_plot_style()
    for name in names:
        model = build_custom_model(name)
        history = engine.train_custom(
            name, model, train_loader, val_loader, criterion, device,
            epochs=args.epochs,
        )
        plotting.plot_history(history, name, out_dir=config.CUSTOM_MODELS_DIR)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def cmd_test_custom(args):
    """'test-custom' command: evaluate the requested custom CNNs on the test set."""
    names = _resolve(args.models, config.CUSTOM_MODELS)
    device, genre_names, _, _, _, test_loader = _prepare(
        normalize=False, batch_size=args.batch
    )
    plotting.set_plot_style()
    for name in names:
        model = build_custom_model(name)
        evaluation.test_model(
            name, model, test_loader, device, genre_names,
            model_dir=config.CUSTOM_MODELS_DIR,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()


def cmd_train_pretrained(args):
    """'train-pretrained' command: fine-tune the backbone × mode matrix."""
    backbones = _resolve(args.backbones, config.PRETRAINED_BACKBONES)
    modes = _resolve(args.modes, config.FINETUNE_MODES)
    device, _, criterion, train_loader, val_loader, _ = _prepare(
        normalize=True, batch_size=args.batch
    )
    plotting.set_plot_style()
    for name in backbones:
        for mode in modes:
            run = f"{name}_{mode}"
            history = engine.finetune(
                name, mode, train_loader, val_loader, criterion, device,
                epochs=args.epochs, accum_steps=args.accum_steps,
            )
            plotting.plot_history(history, run, out_dir=config.FINETUNED_MODELS_DIR)
            gc.collect()
            torch.cuda.empty_cache()


def cmd_test_pretrained(args):
    """'test-pretrained' command: evaluate the requested fine-tuned backbones on the test set."""
    backbones = _resolve(args.backbones, config.PRETRAINED_BACKBONES)
    modes = _resolve(args.modes, config.FINETUNE_MODES)
    device, genre_names, _, _, _, test_loader = _prepare(
        normalize=True, batch_size=args.batch
    )
    plotting.set_plot_style()
    for name in backbones:
        for mode in modes:
            run = f"{name}_{mode}"
            # pretrained=False: the ImageNet weights would be overwritten anyway
            # by the fine-tuned checkpoint, so we skip the download at test time.
            model = build_pretrained_model(name, mode=mode, pretrained=False)
            evaluation.test_model(
                run, model, test_loader, device, genre_names,
                model_dir=config.FINETUNED_MODELS_DIR,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()


def cmd_retrieval(args):
    """'retrieval' command: image-retrieval metrics for the trained checkpoints.

    Gallery = train, query = val. For each requested model (every checkpoint on
    disk when ``--models all``) it extracts the ``.features`` descriptors and
    reports Precision@k and mAP on the genre.
    """
    names = _resolve(args.models, list(retrieval.build_model_catalog()))
    device = _setup_run()
    retrieval.run_retrieval(names, device, batch_size=args.batch, top_k=args.top_k)


def cmd_embeddings(args):
    """'embeddings' command: extract and save descriptors for the chosen models.

    Gallery = train + val, query = test. Saves ``<name>.npz`` (gallery/query
    features, labels and genre names) under ``retrieval_db/`` and prints
    Precision@k / mAP.
    """
    names = _resolve(args.models, list(retrieval.build_model_catalog()))
    device = _setup_run()
    retrieval.save_embeddings(names, device, batch_size=args.batch, top_k=args.top_k)


def cmd_plot_embeddings(args):
    """'plot-embeddings' command: 2D t-SNE cluster plot of the saved descriptors.

    Reads ``retrieval_db/<name>.npz`` (written by 'embeddings') and saves one
    genre-colored scatter per model as ``retrieval_db/clusters_<name>.png``.
    No GPU or dataset access is needed.
    """
    names = _resolve(args.models, list(retrieval.build_model_catalog()))
    plotting.set_plot_style()
    retrieval.plot_embedding_clusters(names, sample_size=args.sample)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser():
    """Build the ArgumentParser with the five subcommands and their defaults."""
    parser = argparse.ArgumentParser(description="WikiArt pipeline - genre classification.")
    sub = parser.add_subparsers(dest="command", required=True)

    # download
    p = sub.add_parser("download", help="Download the dataset (skip if already present).")
    p.add_argument("--force", action="store_true", help="Re-download even if already present.")
    p.set_defaults(func=cmd_download)

    # train-custom
    p = sub.add_parser("train-custom", help="Train one or more custom CNNs.")
    p.add_argument("--models", nargs="+", default=["all"],
                   help=f"Models or 'all'. Available: {config.CUSTOM_MODELS}")
    p.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    p.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    p.set_defaults(func=cmd_train_custom)

    # test-custom
    p = sub.add_parser("test-custom", help="Test one or more custom CNNs.")
    p.add_argument("--models", nargs="+", default=["all"],
                   help=f"Models or 'all'. Available: {config.CUSTOM_MODELS}")
    p.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    p.set_defaults(func=cmd_test_custom)

    # train-pretrained
    p = sub.add_parser("train-pretrained", help="Fine-tune one or more pretrained backbones.")
    p.add_argument("--backbones", nargs="+", default=["all"],
                   help=f"Backbones or 'all'. Available: {config.PRETRAINED_BACKBONES}")
    p.add_argument("--modes", nargs="+", default=["all"],
                   help=f"Modes or 'all'. Available: {config.FINETUNE_MODES}")
    p.add_argument("--epochs", type=int, default=config.FT_EPOCHS)
    p.add_argument("--batch", type=int, default=config.MICRO_BATCH,
                   help="Physical DataLoader batch size (default 128).")
    p.add_argument("--accum-steps", type=int, default=config.ACCUM_STEPS,
                   help="Gradient accumulation; effective batch = batch * accum_steps (default 1).")
    p.set_defaults(func=cmd_train_pretrained)

    # test-pretrained
    p = sub.add_parser("test-pretrained", help="Test one or more fine-tuned backbones.")
    p.add_argument("--backbones", nargs="+", default=["all"],
                   help=f"Backbones or 'all'. Available: {config.PRETRAINED_BACKBONES}")
    p.add_argument("--modes", nargs="+", default=["all"],
                   help=f"Modes or 'all'. Available: {config.FINETUNE_MODES}")
    p.add_argument("--batch", type=int, default=config.MICRO_BATCH)
    p.set_defaults(func=cmd_test_pretrained)

    _retrieval_models = list(retrieval.build_model_catalog())

    # retrieval
    p = sub.add_parser(
        "retrieval",
        help="Image-retrieval metrics (gallery=train, query=val) for trained checkpoints.")
    p.add_argument("--models", nargs="+", default=["all"],
                   help=f"Models or 'all' (missing checkpoints are skipped). Available: {_retrieval_models}")
    p.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    p.add_argument("--top-k", type=int, default=retrieval.TOP_K,
                   help=f"Neighbours for Precision@k / mAP (default {retrieval.TOP_K}).")
    p.set_defaults(func=cmd_retrieval)

    # embeddings
    p = sub.add_parser(
        "embeddings",
        help="Extract and save descriptors (gallery=train+val, query=test) to retrieval_db/.")
    p.add_argument("--models", nargs="+", default=["all"],
                   help=f"Models or 'all' (missing checkpoints are skipped). Available: {_retrieval_models}")
    p.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    p.add_argument("--top-k", type=int, default=retrieval.TOP_K,
                   help=f"Neighbours for Precision@k / mAP (default {retrieval.TOP_K}).")
    p.set_defaults(func=cmd_embeddings)

    # plot-embeddings
    p = sub.add_parser(
        "plot-embeddings",
        help="2D t-SNE cluster plots of the descriptors saved by 'embeddings'.")
    p.add_argument("--models", nargs="+", default=["all"],
                   help=f"Models or 'all' (missing .npz files are skipped). Available: {_retrieval_models}")
    p.add_argument("--sample", type=int, default=retrieval.TSNE_SAMPLE_SIZE,
                   help=f"Max gallery points fed to t-SNE (default {retrieval.TSNE_SAMPLE_SIZE}).")
    p.set_defaults(func=cmd_plot_embeddings)

    return parser


def main():
    """Entry point: parse the arguments and run the chosen command."""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
