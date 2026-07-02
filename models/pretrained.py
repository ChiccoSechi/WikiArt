"""Pretrained backbones (ImageNet-1k) with a custom head.

Supported backbones: alexnet (torchvision), resnet50 / seresnet50 /
convnext_tiny (timm). All expect 224x224 input. PretrainedCNN exposes the same
.features/.classifier structure as the custom CNNs, so the training/evaluation
loops stay unchanged.
"""
import torch
import torch.nn as nn
import timm
import torchvision.models as tvm

import config


def build_backbone(name, pretrained=True):
    """Build a backbone that maps an image to a feature vector.

    Native pooling: ConvNeXt keeps its final LayerNorm.

    Args:
        name: one of 'alexnet', 'resnet50', 'seresnet50', 'convnext_tiny'.
        pretrained: if True, load the ImageNet-1k weights.

    Returns:
        tuple (backbone, feat_dim), where backbone(x) -> (B, feat_dim).
    """
    if name == "alexnet":
        weights = tvm.AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = nn.Sequential(
            tvm.alexnet(weights=weights).features,   # (B, 256, 6, 6)
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),                            # (B, 256)
        )
        return backbone, 256

    backbone = timm.create_model(
        config.PRETRAINED_WEIGHTS[name],
        pretrained=pretrained,
        num_classes=0,
        global_pool="avg",                           # (B, C)
    )
    return backbone, backbone.num_features


class PretrainedCNN(nn.Module):
    """Backbone + head Linear(feat_dim,256)->Linear(256,num_classes)."""

    def __init__(self, name, num_classes=10, mode="full", pretrained=True):
        """Build backbone + head.

        Args:
            name: backbone name (see build_backbone).
            num_classes: number of output classes.
            mode: 'full' (all trainable) | 'feature_extraction' (frozen backbone).
            pretrained: if True, load the backbone's ImageNet-1k weights.
        """
        super().__init__()
        self.name, self.mode = name, mode
        self.features, feat_dim = build_backbone(name, pretrained)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        if mode == "feature_extraction":
            for p in self.features.parameters():
                p.requires_grad = False
            self.features.eval()

    def forward(self, x):
        """(B, 3, 224, 224) -> (B, num_classes)."""
        return self.classifier(self.features(x))

    def train(self, mode=True):
        """Override: in feature_extraction keep the backbone in eval() even in training.

        This keeps BatchNorm and Dropout of the frozen backbone fixed. The
        parameter is named ``mode`` to respect the ``nn.Module.train`` signature
        (so ``.train(mode)`` and ``.eval()`` work both positionally and by
        keyword).

        Args:
            mode (bool): True for training, False for evaluation. Default: True.

        Returns:
            PretrainedCNN: ``self``, as per the ``nn.Module`` convention.
        """
        super().train(mode)
        if self.mode == "feature_extraction":
            self.features.eval()   # frozen backbone: BN/Dropout kept fixed
        return self


def build_optimizer(
    model,
    mode="full",
    head_lr=config.HEAD_LR,
    backbone_lr=config.BACKBONE_LR,
    weight_decay=config.WEIGHT_DECAY,
):
    """Build the AdamW optimizer suited to the fine-tuning mode.

    'full' -> discriminative LRs (low for backbone, high for head).
    'feature_extraction' -> head only.

    Args:
        model: a PretrainedCNN instance.
        mode: 'full' | 'feature_extraction'.
        head_lr: learning rate of the head.
        backbone_lr: learning rate of the backbone (used only in 'full').
        weight_decay: AdamW weight decay.

    Returns:
        a configured torch.optim.AdamW.
    """
    head = list(model.classifier.parameters())
    if mode == "feature_extraction":
        return torch.optim.AdamW(head, lr=head_lr, weight_decay=weight_decay)
    return torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": backbone_lr},
            {"params": head, "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )
