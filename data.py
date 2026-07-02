"""WikiArt dataset handling: download, loading, splitting, preprocessing.

Dataset: https://huggingface.co/datasets/huggan/wikiart
Predicts the *genre* (10 classes, excluding "Unknown Genre").
"""
import os

import torch
from datasets import load_dataset, load_from_disk
from dotenv import load_dotenv
from torch.utils.data import DataLoader
from torchvision import transforms

import config


# ---------------------------------------------------------------------------
# Download / loading
# ---------------------------------------------------------------------------
def download_dataset(dataset_dir=config.DATASET_DIR, force=False):
    """Download the WikiArt dataset from Hugging Face and prepare it on disk.

    Downloads the ``train`` split of ``huggan/wikiart``, keeps only the
    ``image`` and ``genre`` columns, drops images labelled ``"Unknown Genre"``
    and saves the result to ``dataset_dir`` with ``save_to_disk`` (Arrow
    format). The Hugging Face token is read from the ``HF_TOKEN`` environment
    variable (loaded from a ``.env`` file if present); if missing, an anonymous
    download is still attempted.

    Args:
        dataset_dir (str): destination folder on disk.
            Default: ``config.DATASET_DIR``.
        force (bool): if True, re-download even when ``dataset_dir`` already
            exists; if False (default) and the folder exists, return immediately.

    Returns:
        None. The effect is writing the dataset to disk.
    """
    if os.path.isdir(dataset_dir) and not force:
        print(f"Dataset already present in '{dataset_dir}', skipping download.")
        return

    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if token:
        ds = load_dataset("huggan/wikiart", split="train", token=token)
    else:
        ds = load_dataset("huggan/wikiart", split="train")

    ds = ds.select_columns(["image", "genre"])

    # Drop images with unknown genre
    unknown_idx = ds.features["genre"].str2int("Unknown Genre")
    ds = ds.filter(lambda x: x["genre"] != unknown_idx)

    ds.save_to_disk(dataset_dir)
    print(f"Dataset saved to '{dataset_dir}'.")


def load_splits(dataset_dir=config.DATASET_DIR, seed=config.SEED):
    """Load the dataset from disk and split it into train/validation/test.

    Performs two genre-stratified splits: first 80/20 (train vs rest), then
    50/50 on the rest (val vs test), yielding an 80/10/10 partition.
    Stratification preserves the per-genre proportions in each split. The
    returned datasets are *raw*: no transforms are applied, so ``ds["genre"]``
    can still be accessed quickly (useful for the loss weights).

    Args:
        dataset_dir (str): folder of the saved dataset. Default: ``config.DATASET_DIR``.
        seed (int): split seed, for reproducibility. Default: ``config.SEED``.

    Returns:
        tuple: ``(train_ds, val_ds, test_ds)``, three raw ``datasets.Dataset``
        objects (~80% / ~10% / ~10% of the examples).
    """
    ds = load_from_disk(dataset_dir)
    train = ds.train_test_split(test_size=0.2, stratify_by_column="genre", seed=seed)
    val_test = train["test"].train_test_split(
        test_size=0.5, stratify_by_column="genre", seed=seed
    )
    return train["train"], val_test["train"], val_test["test"]


def get_genre_names(ds):
    """Extract the human-readable genre names from the dataset metadata.

    Reads the labels from the categorical ``genre`` feature and excludes
    ``"Unknown Genre"`` (removed at download time), so that the order of the
    names matches the class indices used by model, metrics and plots.

    Args:
        ds (datasets.Dataset): any split that keeps the ``genre`` feature
            (typically one of the raw datasets from :func:`load_splits`).

    Returns:
        list[str]: genre names ordered by class index.
    """
    return [name for name in ds.features["genre"].names if name != "Unknown Genre"]


# ---------------------------------------------------------------------------
# Preprocessing / data augmentation
# ---------------------------------------------------------------------------
def build_transforms(normalize=False):
    """Build the preprocessing pipelines for training and evaluation.

    The train pipeline includes data augmentation (random crop, flip, rotation,
    color jitter, random erasing); the eval pipeline is deterministic (resize +
    center crop). The ``normalize`` flag is the only difference between custom
    and pretrained models: ImageNet backbones require normalization with
    ImageNet mean/std, custom models do not.

    Order of operations (identical to the original notebook):
        train: Resize(256) -> RandomCrop(224) -> flip/rotate/jitter -> ToTensor
               -> [Normalize] -> RandomErasing
        eval : Resize(256) -> CenterCrop(224) -> ToTensor -> [Normalize]

    Args:
        normalize (bool): if True, append ``Normalize`` with
            ``config.IMAGENET_MEAN``/``STD`` (use for pretrained models);
            if False, omit it (custom models). Default: False.

    Returns:
        tuple: ``(train_transform, eval_transform)``, two
        ``torchvision.transforms.Compose``.
    """
    train_ops = [
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(0.3),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
    ]
    eval_ops = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ]
    if normalize:
        norm = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)
        train_ops.append(norm)
        eval_ops.append(norm)
    train_ops.append(transforms.RandomErasing(p=0.2, scale=(0.05, 0.2)))

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def _with_transform(ds, transform):
    """Attach a torchvision transform to the dataset, applied lazily.

    The transform runs on-the-fly on every access to the examples (images are
    converted to RGB before transformation), avoiding materializing the whole
    preprocessed dataset in memory. ``with_transform`` returns a new dataset and
    does not mutate the original.

    Args:
        ds (datasets.Dataset): raw dataset with the ``image`` column (PIL).
        transform (Callable): torchvision pipeline to apply to each image.

    Returns:
        datasets.Dataset: a new dataset that applies the transform on-the-fly.
    """
    def _preprocess(batch):
        batch["image"] = [transform(img.convert("RGB")) for img in batch["image"]]
        return batch

    return ds.with_transform(_preprocess)


def collate_fn(batch):
    """Aggregate a list of examples into a batch of tensors for the DataLoader.

    Stacks the images (already tensors after the transforms) along the batch
    dimension and collects the genre labels into an integer tensor.

    Args:
        batch (list[dict]): examples, each with keys ``image`` (a ``(C, H, W)``
            tensor) and ``genre`` (int).

    Returns:
        tuple: ``(images, labels)`` with ``images`` a ``FloatTensor (B, C, H, W)``
        and ``labels`` a ``LongTensor (B,)``.
    """
    images = torch.stack([b["image"] for b in batch])
    labels = torch.tensor([b["genre"] for b in batch], dtype=torch.long)
    return images, labels


def build_dataloaders(
    train_ds,
    val_ds,
    test_ds,
    normalize=False,
    batch_size=config.BATCH_SIZE,
    num_workers=config.NUM_WORKERS,
):
    """Apply the transforms to the three splits and build their DataLoaders.

    The train split gets the augmentation pipeline; val and test get the
    deterministic eval pipeline. Only the train loader uses ``shuffle=True``.
    The raw datasets passed in are not mutated (``with_transform`` creates new
    objects), so their ``genre`` stays accessible for computing the loss
    weights. ``persistent_workers`` is enabled only if ``num_workers > 0``.

    Args:
        train_ds, val_ds, test_ds (datasets.Dataset): the three raw splits from
            :func:`load_splits`.
        normalize (bool): forwarded to :func:`build_transforms`
            (True for pretrained models, False for custom). Default: False.
        batch_size (int): batch size for all three loaders.
            Default: ``config.BATCH_SIZE``.
        num_workers (int): data-loading worker processes per loader.
            Default: ``config.NUM_WORKERS``.

    Returns:
        tuple: ``(train_loader, val_loader, test_loader)``, three
        ``torch.utils.data.DataLoader``.
    """
    train_tf, eval_tf = build_transforms(normalize)
    train_ds = _with_transform(train_ds, train_tf)
    val_ds = _with_transform(val_ds, eval_tf)
    test_ds = _with_transform(test_ds, eval_tf)

    persistent = num_workers > 0
    common = dict(
        num_workers=num_workers,
        persistent_workers=persistent,
        collate_fn=collate_fn,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader, test_loader
