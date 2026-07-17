# WikiArt - Art Genre Classification

Train and evaluate image classifiers that predict the **genre** of an artwork
(10 classes) from the [huggan/wikiart](https://huggingface.co/datasets/huggan/wikiart)
dataset.

The project compares three families of models:

- **Custom CNNs** trained from scratch: `cnn_classic`, `cnn_residual`, `cnn_attention`.
- **Pretrained backbones with a frozen backbone** (*feature extraction*): only the
  classification head is trained on top of ImageNet-1k features.
- **Pretrained backbones fine-tuned end-to-end** (*full*): the whole network is
  trained, backbone included, with discriminative learning rates.

Backbones: `alexnet`, `resnet50`, `seresnet50`, `convnext_tiny`.

Beyond classification, the trained checkpoints are also reused as **image
retrieval** descriptors: `model.features` turns each image into a vector, and
the most similar artworks are ranked by cosine similarity (evaluated with
Precision@k and mAP@k on the genre), with a 2D t-SNE view of the embedding
clusters.

The logic lives in reusable Python modules; `main.py` exposes a CLI and
`wikiart.ipynb` is an interactive jupyter notebook over the same modules.

## Requirements

- Python 3.12 and a **CUDA GPU (mandatory)**: the code raises an error and stops
  if no CUDA GPU is available.
- A Hugging Face token to download the dataset.

> *Tested on an NVIDIA RTX 2070 (8 GB VRAM): all models (custom and pretrained)
> fit at the default batch size of 128. The only memory adjustment is gradient
> checkpointing, which the code enables automatically for `convnext_tiny` in
> `full` fine-tuning; no other backbone or mode needs it.*

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Install PyTorch (MANDATORY).** `torch` and `torchvision` are **not** listed in
`requirements.txt`, because the correct build depends on your CUDA version.
Since the project requires a CUDA GPU, install the CUDA build from the official
selector at **https://pytorch.org/get-started/locally/** (choose your OS, the
`pip` package manager, and your CUDA version). 

Create a `.env` file in the project root with your Hugging Face token (faster download -  not mandatory):

```
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
```

You can create a token at **https://huggingface.co/settings/tokens** (a read-only token is enough).

## Usage (CLI)

The pipeline is driven by `main.py` through eight subcommands. A typical run goes
download → train → test, then optionally retrieval:

```bash
# 1. Download the dataset (skipped if ./wikiart_dataset already exists)
python main.py download

# 2. Train the custom CNNs from scratch
python main.py train-custom --models all

# 3. Evaluate the custom CNNs on the test set
python main.py test-custom --models all

# 4. Fine-tune the pretrained backbones (backbone × mode matrix)
python main.py train-pretrained --backbones all --modes all

# 5. Evaluate the fine-tuned backbones
python main.py test-pretrained --backbones all --modes all

# 6. Image-retrieval metrics for every trained checkpoint (gallery=train, query=val)
python main.py retrieval --models all

# 7. Extract and save the retrieval descriptors (gallery=train+val, query=test)
python main.py embeddings --models all

# 8. 2D t-SNE cluster plots of the saved descriptors (no GPU needed)
python main.py plot-embeddings --models all
```

Every subcommand has its own `--help`, e.g. `python main.py train-pretrained --help`.

### Subcommands

| Command            | What it does |
|--------------------|--------------|
| `download`         | Download and prepare the dataset into `./wikiart_dataset` |
| `train-custom`     | Train the from-scratch CNNs (checkpoints in `custom_models/`) |
| `test-custom`      | Evaluate the from-scratch CNNs |
| `train-pretrained` | Fine-tune the pretrained backbones (checkpoints in `finetuned_models/`) |
| `test-pretrained`  | Evaluate the fine-tuned backbones |
| `retrieval`        | Image-retrieval metrics (Precision@k, mAP@k) for the trained checkpoints; gallery = train, query = val |
| `embeddings`       | Extract and save the retrieval descriptors to `retrieval_db/<model>.npz`; gallery = train + val, query = test |
| `plot-embeddings`  | 2D t-SNE cluster plots of the saved descriptors (`retrieval_db/clusters_<model>.png`); reads the `.npz`, no GPU needed |

### Parameters

**`download`**

| Flag      | Type | Default | Description |
|-----------|------|---------|-------------|
| `--force` | flag | off     | Re-download even if `./wikiart_dataset` already exists. |

**`train-custom`** / **`test-custom`**

| Flag       | Allowed values | Default | Description |
|------------|----------------|---------|-------------|
| `--models` | one or more of `cnn_classic`, `cnn_residual`, `cnn_attention`, or `all` | `all` | Which custom models to train/test (space-separated for multiple). |
| `--epochs` | int | `50` | *(train only)* Number of training epochs. |
| `--batch`  | int | `128` | DataLoader batch size. |

**`train-pretrained`** / **`test-pretrained`**

| Flag            | Allowed values | Default | Description |
|-----------------|----------------|---------|-------------|
| `--backbones`   | one or more of `alexnet`, `resnet50`, `seresnet50`, `convnext_tiny`, or `all` | `all` | Which backbones to use. |
| `--modes`       | one or more of `feature_extraction`, `full`, or `all` | `all` | `feature_extraction` = frozen backbone, train only the head; `full` = end-to-end fine-tuning with discriminative LRs. Multiple values run the backbone × mode matrix. |
| `--epochs`      | int | `20` | *(train only)* Number of epochs. `full` fine-tuning often benefits from more (e.g. `--epochs 30`). |
| `--batch`       | int | `128` | Physical DataLoader batch size. |
| `--accum-steps` | int | `1` | *(train only)* Gradient accumulation steps. The **effective batch** is `batch × accum_steps`: useful to simulate a large batch with limited GPU memory. |

**`retrieval`** / **`embeddings`**

| Flag       | Allowed values | Default | Description |
|------------|----------------|---------|-------------|
| `--models` | one or more model names, or `all` | `all` | Which trained checkpoints to use. Custom models keep their plain name (`cnn_classic`, ...); pretrained ones are `<backbone>_<mode>` (`resnet50_full`, `convnext_tiny_feature_extraction`, ...). Missing checkpoints are **skipped with a warning**, so `all` works even if only some models are trained; if none is available the command exits with an error. |
| `--batch`  | int | `128` | DataLoader batch size for feature extraction. |
| `--top-k`  | int | `10`  | Number of nearest neighbours used for Precision@k and mAP@k (clamped to the gallery size). |

**`plot-embeddings`**

| Flag       | Allowed values | Default | Description |
|------------|----------------|---------|-------------|
| `--models` | one or more model names, or `all` | `all` | Which saved descriptors to plot (`retrieval_db/<model>.npz`, written by `embeddings`). Missing files are skipped with a warning. |
| `--sample` | int | `5000` | Max gallery points fed to t-SNE (it scales poorly beyond a few thousand points). |

> *Notes*
> - `--models`, `--backbones` and `--modes` accept multiple space-separated values; the keyword `all` expands to the full set. An unknown value stops with an error listing the valid ones.
> - Run order matters: `download` before training, and training before testing. `test-*` loads the `best_*.pth` checkpoint and fails if the model has not been trained yet.
> - Normalization is handled automatically: custom commands use non-normalized images, pretrained commands use ImageNet normalization; so there is nothing to set, but don't mix checkpoints between the two families.
> - All default values (learning rate, weight decay, seed, number of DataLoader workers, pretrained weight tags, etc.) live in `config.py`.

### Examples

```bash
# Quick smoke test: one custom model, few epochs
python main.py train-custom --models cnn_attention --epochs 5

# One backbone in both modes (frozen backbone and full fine-tuning)
python main.py train-pretrained --backbones resnet50 --modes feature_extraction full

# Effective batch of 128 with only 32 samples per step (low-memory GPU)
python main.py train-pretrained --backbones convnext_tiny --modes full --batch 32 --accum-steps 4 --epochs 30

# Evaluate the whole pretrained matrix (4 backbones × 2 modes)
python main.py test-pretrained --backbones all --modes all

# Retrieval metrics for two specific checkpoints, top-5 neighbours
python main.py retrieval --models cnn_attention resnet50_full --top-k 5

# Save the descriptors of the best models for later reuse, then plot their clusters
python main.py embeddings --models cnn_attention convnext_tiny_full
python main.py plot-embeddings --models cnn_attention convnext_tiny_full
```

## Gradio UI

![Demo](docs/wikiart.gif)

```bash
python gradio_UI.py
```

Starts a standalone web app (not part of the CLI). Upload an artwork, press
**Analyze**, and two things happen:

- **Classification** — every model with a trained checkpoint predicts the
  genre. The results appear in a comparison table sorted by confidence, and a
  dropdown lets you inspect one model at a time with its full 10-genre
  probability distribution.
- **Retrieval** — models that also have saved descriptors in `retrieval_db/`
  (produced by `python main.py embeddings`) additionally show the **top-10
  most similar artworks** from the gallery (train + val), ranked by cosine
  similarity and displayed at full resolution from the local dataset. The
  `TOP_K` constant at the top of `gradio_UI.py` controls how many.

A single forward pass per model produces both the prediction and the retrieval
descriptor; switching model in the dropdown reuses the cached results without
re-running inference. Models and gallery descriptors are loaded lazily on
first use and then kept in memory.

Requirements: the local dataset in `wikiart_dataset/`, at least one trained
checkpoint, and a CUDA GPU (project-wide requirement). At startup the app
prints which models support classification and retrieval, and exits with an
error if no checkpoint is found.

### Try it without training from scratch

You don't need to train everything yourself to use the UI. All the trained
checkpoints and retrieval descriptors are published as support material on
Hugging Face at **https://huggingface.co/ChiccoSechi/WikiArt_support** and can
be downloaded straight into the project directories:

```bash
pip install -U huggingface_hub

# from-scratch CNN checkpoints    -> custom_models/
hf download ChiccoSechi/WikiArt_support --include "custom_models/*"    --local-dir .
# fine-tuned backbone checkpoints -> finetuned_models/
hf download ChiccoSechi/WikiArt_support --include "finetuned_models/*" --local-dir .
# retrieval descriptors (.npz)    -> retrieval_db/
hf download ChiccoSechi/WikiArt_support --include "retrieval_db/*"     --local-dir .
```

The folders in the repo mirror the ones the code expects (`custom_models/`,
`finetuned_models/`, `retrieval_db/`), so once downloaded the app picks them up
automatically. You still need the local dataset (`python main.py download`) for
the retrieval panel, which displays the actual gallery images from disk.

## Notebook

`jupyter notebook wikiart.ipynb` mirrors the same flow in ordered sections
(Setup → Data → Custom Train/Test → Pretrained Train/Test → Retrieval),
importing the same modules, with `%autoreload` so edits to the modules are picked
up without restarting the kernel. The first cell also documents the dataset, the
split, the loss and the outputs.