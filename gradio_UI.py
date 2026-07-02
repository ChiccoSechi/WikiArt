"""Standalone Gradio UI: genre classification + similar-artwork retrieval.

Run with ``python gradio_UI.py`` (the CLI in :mod:`main` is not involved).

The user uploads an artwork; every model with a trained checkpoint predicts the
genre (comparison table + full 10-genre distribution), and the models that also
have saved descriptors in ``retrieval_db/`` (see ``python main.py embeddings``)
show the ``TOP_K`` most similar artworks from the gallery (train + val),
retrieved by cosine similarity and displayed at full resolution from the local
dataset.

One forward pass per model produces both outputs: ``model.features`` gives the
retrieval descriptor (4D custom maps are average-pooled, as everywhere else in
the project) and ``model.classifier`` on top gives the genre logits. Models and
gallery descriptors are loaded lazily on first use and then cached.

Requires: the local dataset in ``wikiart_dataset/`` (retrieved images are read
from it), at least one checkpoint, and a CUDA GPU (project-wide requirement).
"""
import os

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from datasets import concatenate_datasets

import config
import data
import retrieval
import utils

TOP_K = 10


# ---------------------------------------------------------------------------
# Startup: device, data, available models
# ---------------------------------------------------------------------------
DEVICE = config.get_device()
CATALOG = retrieval.build_model_catalog()

_train_ds, _val_ds, _ = data.load_splits()
GENRE_NAMES = data.get_genre_names(_train_ds)
GALLERY_IMAGES = concatenate_datasets([_train_ds, _val_ds])  # row i <-> npz feature row i

# Deterministic eval transforms, one per normalization flavour (custom vs pretrained).
EVAL_TF = {flag: data.build_transforms(normalize=flag)[1] for flag in (False, True)}

# Models usable for classification (checkpoint on disk) and, among those, the
# ones that can also retrieve (saved descriptors in retrieval_db/).
CLS_MODELS = [name for name, spec in CATALOG.items()
              if os.path.isfile(utils.checkpoint_path(spec["model_dir"], name))]
RET_MODELS = [name for name in CLS_MODELS
              if os.path.isfile(os.path.join(retrieval.RETRIEVAL_DB_DIR, f"{name}.npz"))]

_model_cache = {}    # name -> loaded model in eval() on DEVICE
_gallery_cache = {}  # name -> (L2-normalized gallery features, gallery labels)


def _get_model(name):
    """Load a checkpointed model on first use and cache it."""
    if name not in _model_cache:
        spec = CATALOG[name]
        model = utils.load_checkpoint(spec["build"](), spec["model_dir"], name, DEVICE)
        model.eval()
        _model_cache[name] = model
    return _model_cache[name]


def _get_gallery(name):
    """Load a model's saved gallery descriptors on first use and cache them."""
    if name not in _gallery_cache:
        db = np.load(os.path.join(retrieval.RETRIEVAL_DB_DIR, f"{name}.npz"))
        features = retrieval.l2_normalize(db["gallery_features"].astype(np.float32))
        _gallery_cache[name] = (features, db["gallery_labels"])
    return _gallery_cache[name]


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def _forward(name, image):
    """Single forward pass: genre probabilities + retrieval descriptor.

    Args:
        name: catalog name of the model.
        image: query as a PIL image (any size/mode).

    Returns:
        tuple: ``(probs, descriptor)`` - softmax over the 10 genres ``(10,)``
        and the L2-unnormalized feature vector ``(D,)``, both as numpy arrays.
    """
    model = _get_model(name)
    transform = EVAL_TF[CATALOG[name]["needs_normalization"]]
    x = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    features = model.features(x)
    logits = model.classifier(features)
    if features.dim() == 4:                                   # custom: (1, C, H, W) -> (1, C)
        features = F.adaptive_avg_pool2d(features, 1).flatten(1)

    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    return probs, features.squeeze(0).cpu().numpy()


def _similar_artworks(name, descriptor):
    """Top-K gallery artworks by cosine similarity for one model.

    Returns:
        list[tuple]: ``(PIL image, "genre - sim 0.93")`` pairs for gr.Gallery.
    """
    gallery_features, gallery_labels = _get_gallery(name)
    query = descriptor / (np.linalg.norm(descriptor) + 1e-8)
    similarities = gallery_features @ query

    k = min(TOP_K, gallery_features.shape[0])
    top = np.argpartition(-similarities, k - 1)[:k]
    top = top[np.argsort(-similarities[top])]

    return [(GALLERY_IMAGES[int(i)]["image"],
             f"{GENRE_NAMES[gallery_labels[i]]} - sim {similarities[i]:.2f}")
            for i in top]


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------
def analyze(image):
    """'Analyze' click: run every available model on the uploaded image.

    Returns the comparison table (sorted by confidence), the dropdown set to
    the most confident model, its full genre distribution, its top-K similar
    artworks, and the per-model descriptors kept in State so that switching
    model in the dropdown does not re-run inference.
    """
    if image is None:
        raise gr.Error("Upload an image first.")

    runs = {}
    for name in CLS_MODELS:
        probs, descriptor = _forward(name, image)
        runs[name] = {"probs": probs, "descriptor": descriptor}

    ranked = sorted(runs, key=lambda n: runs[n]["probs"].max(), reverse=True)
    table = [[name,
              GENRE_NAMES[int(runs[name]["probs"].argmax())],
              round(float(runs[name]["probs"].max()), 4),
              "yes" if name in RET_MODELS else "no"]
             for name in ranked]

    best = ranked[0]
    label, gallery, status = _model_view(best, runs)
    state = {name: {"probs": run["probs"].tolist(),
                    "descriptor": run["descriptor"].tolist()} for name, run in runs.items()}
    return table, gr.update(value=best), label, gallery, status, state


def switch_model(name, state):
    """Dropdown change: refresh distribution + similar artworks from cached state."""
    if not state or name not in state:
        return gr.update(), gr.update(), gr.update()
    runs = {n: {"probs": np.asarray(r["probs"]),
                "descriptor": np.asarray(r["descriptor"], dtype=np.float32)}
            for n, r in state.items()}
    return _model_view(name, runs)


def _model_view(name, runs):
    """Distribution label + retrieval gallery + status line for one model."""
    probs = runs[name]["probs"]
    label = {GENRE_NAMES[i]: float(probs[i]) for i in range(len(GENRE_NAMES))}
    if name in RET_MODELS:
        gallery = _similar_artworks(name, np.asarray(runs[name]["descriptor"], dtype=np.float32))
        status = f"**{name}** - top-{TOP_K} most similar artworks in the gallery (train + val)."
    else:
        gallery = []
        status = (f"**{name}** has no saved descriptors - run "
                  f"`python main.py embeddings --models {name}` to enable retrieval.")
    return label, gallery, status


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_app():
    """Assemble the Blocks layout: input | classification table, then retrieval."""
    with gr.Blocks(title="WikiArt - Genre Classification & Retrieval") as demo:
        gr.Markdown(
            "# WikiArt - Genre Classification & Retrieval\n"
            "Upload an artwork: every trained model predicts its **genre**, and the "
            "models with saved descriptors also retrieve the most similar artworks "
            "from the collection."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="Artwork", sources=["upload", "clipboard"])
                analyze_btn = gr.Button("Analyze", variant="primary")
            with gr.Column(scale=2):
                table_out = gr.Dataframe(
                    headers=["model", "predicted genre", "confidence", "retrieval"],
                    label="Classification - all available models",
                    interactive=False,
                )
                model_dd = gr.Dropdown(
                    choices=CLS_MODELS, value=CLS_MODELS[0],
                    label="Model detail (distribution + similar artworks)",
                )
                label_out = gr.Label(num_top_classes=len(GENRE_NAMES),
                                     label="Genre distribution")

        gr.Markdown("## Similar artworks")
        status_out = gr.Markdown()
        gallery_out = gr.Gallery(columns=min(TOP_K, 5), height=640, label="Top matches")
        state = gr.State()

        analyze_btn.click(
            analyze, inputs=[image_in],
            outputs=[table_out, model_dd, label_out, gallery_out, status_out, state],
        )
        model_dd.change(
            switch_model, inputs=[model_dd, state],
            outputs=[label_out, gallery_out, status_out],
        )
    return demo


if __name__ == "__main__":
    if not CLS_MODELS:
        raise SystemExit(
            "No trained checkpoints found: train at least one model "
            "(e.g. `python main.py train-custom --models cnn_classic`) first."
        )
    print(f"Classification models: {CLS_MODELS}")
    print(f"Retrieval models     : {RET_MODELS}")
    build_app().launch()
