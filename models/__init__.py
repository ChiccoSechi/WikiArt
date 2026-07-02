"""Model registry: build by name (custom + pretrained)."""
import config

from .custom import CNN_Classic, CNN_Residual, CNN_Attention
from .pretrained import PretrainedCNN, build_backbone, build_optimizer

_CUSTOM_BUILDERS = {
    "cnn_classic": CNN_Classic,
    "cnn_residual": CNN_Residual,
    "cnn_attention": CNN_Attention,
}


def build_custom_model(name, num_classes=config.NUM_CLASSES):
    """Instantiate a custom CNN from its name.

    Args:
        name (str): model identifier, one of the keys of ``_CUSTOM_BUILDERS``
            (``cnn_classic``, ``cnn_residual``, ``cnn_attention``).
        num_classes (int): number of output classes. Default: ``config.NUM_CLASSES``.

    Returns:
        torch.nn.Module: the requested custom model, not yet moved to a device.

    Raises:
        ValueError: if ``name`` is not a known custom model.
    """
    if name not in _CUSTOM_BUILDERS:
        raise ValueError(
            f"Unknown custom model: {name!r}. "
            f"Available: {list(_CUSTOM_BUILDERS)}"
        )
    return _CUSTOM_BUILDERS[name](num_classes=num_classes)


def build_pretrained_model(name, num_classes=config.NUM_CLASSES, mode="full", pretrained=True):
    """Instantiate a pretrained backbone with a custom classification head.

    Args:
        name (str): backbone, one of ``config.PRETRAINED_BACKBONES``
            (``alexnet``, ``resnet50``, ``seresnet50``, ``convnext_tiny``).
        num_classes (int): number of output classes. Default: ``config.NUM_CLASSES``.
        mode (str): ``full`` (all trainable) or ``feature_extraction``
            (frozen backbone). Default: ``full``.
        pretrained (bool): if True, load the backbone's ImageNet-1k weights.
            Default: True.

    Returns:
        PretrainedCNN: the requested model, not yet moved to a device.

    Raises:
        ValueError: if ``name`` is not a known backbone.
    """
    if name not in config.PRETRAINED_BACKBONES:
        raise ValueError(
            f"Unknown backbone: {name!r}. "
            f"Available: {config.PRETRAINED_BACKBONES}"
        )
    return PretrainedCNN(name, num_classes, mode, pretrained)


__all__ = [
    "CNN_Classic",
    "CNN_Residual",
    "CNN_Attention",
    "PretrainedCNN",
    "build_backbone",
    "build_optimizer",
    "build_custom_model",
    "build_pretrained_model",
]
