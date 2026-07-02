"""Custom CNN architectures (from scratch).

All of them expose the .features -> .classifier pair so they are compatible with
the same training/evaluation loop (contract shared with the pretrained models).

Block pipeline: 5 downsampling stages 224->7, channels 3->512, then
AdaptiveAvgPool -> Linear(512,256) -> Linear(256, num_classes).
"""
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# CLASSIC CNN
# ---------------------------------------------------------------------------
class ConvClassicBlock(nn.Module):
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2 block (halves H and W)."""

    def __init__(self, input_channels, output_channels):
        """Build the block.

        Args:
            input_channels: input channels.
            output_channels: output channels (of the convolution).
        """
        super().__init__()
        self.convolution = nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1)
        self.normalization = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU()
        self.downsample = nn.MaxPool2d(2, 2)

    def forward(self, x):
        """(B, in, H, W) -> (B, out, H/2, W/2)."""
        x = self.convolution(x)
        x = self.normalization(x)
        x = self.relu(x)
        x = self.downsample(x)
        return x


class CNN_Classic(nn.Module):
    """CNN with 5 conv/BN/ReLU/pool blocks plus the shared head."""

    def __init__(self, num_classes=10):
        """Args: num_classes -- number of output classes."""
        super().__init__()
        self.features = nn.Sequential(
            ConvClassicBlock(3, 32),      # -> (32, 112, 112)
            ConvClassicBlock(32, 64),     # -> (64, 56, 56)
            ConvClassicBlock(64, 128),    # -> (128, 28, 28)
            ConvClassicBlock(128, 256),   # -> (256, 14, 14)
            ConvClassicBlock(256, 512),   # -> (512, 7, 7)
        )
        self.classifier = _build_head(512, num_classes)

    def forward(self, x):
        """(B, 3, 224, 224) -> (B, num_classes)."""
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# RESIDUAL CNN
# ---------------------------------------------------------------------------
class ConvResidualBlock(nn.Module):
    """Like ConvClassicBlock, but adds a shortcut (1x1 conv + pool) to the output."""

    def __init__(self, input_channels, output_channels):
        """Args: input_channels, output_channels -- input/output channels."""
        super().__init__()
        self.convolution = nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1)
        self.normalization = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU()
        self.downsample = nn.MaxPool2d(2, 2)
        self.shortcut = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=1),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        """(B, in, H, W) -> (B, out, H/2, W/2), with a residual connection."""
        residual = self.shortcut(x)     # (in, H, W) -> (out, H/2, W/2)
        x = self.convolution(x)
        x = self.normalization(x)
        x = self.relu(x)
        x = self.downsample(x)
        return x + residual


class CNN_Residual(nn.Module):
    """CNN with 5 residual blocks plus the shared head."""

    def __init__(self, num_classes=10):
        """Args: num_classes -- number of output classes."""
        super().__init__()
        self.features = nn.Sequential(
            ConvResidualBlock(3, 32),
            ConvResidualBlock(32, 64),
            ConvResidualBlock(64, 128),
            ConvResidualBlock(128, 256),
            ConvResidualBlock(256, 512),
        )
        self.classifier = _build_head(512, num_classes)

    def forward(self, x):
        """(B, 3, 224, 224) -> (B, num_classes)."""
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# ATTENTION CNN (CBAM-style)
# ---------------------------------------------------------------------------
class ChannelAttention(nn.Module):
    """Channel attention (CBAM): shared MLP over avg-pool and max-pool."""

    def __init__(self, channels, reduction=16):
        """Args: channels -- input channels; reduction -- MLP bottleneck factor."""
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(),
            nn.Linear(max(channels // reduction, 4), channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """Rescale the channels of x with the attention weights. Shape unchanged."""
        avg = self.mlp(self.avg_pool(x))            # (B, C)
        mx = self.mlp(self.max_pool(x))             # (B, C)
        out = self.sigmoid(avg + mx)                # (B, C)
        return x * out.unsqueeze(2).unsqueeze(3)    # (B, C, H, W)


class SpatialAttention(nn.Module):
    """Spatial attention (CBAM): 7x7 conv over avg/max along the channels."""

    def __init__(self):
        """Initialize the 7x7 conv (2 channels -> 1) and the sigmoid."""
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """Rescale x spatially with the attention map. Shape unchanged."""
        avg = torch.mean(x, dim=1, keepdim=True)     # (B, 1, H, W)
        mx, _ = torch.max(x, dim=1, keepdim=True)    # (B, 1, H, W)
        out = torch.cat([avg, mx], dim=1)            # (B, 2, H, W)
        out = self.sigmoid(self.conv(out))           # (B, 1, H, W)
        return x * out


class ConvAttentionBlock(nn.Module):
    """Classic conv block followed by channel and spatial attention."""

    def __init__(self, input_channels, output_channels, reduction=16):
        """Args: input_channels, output_channels, reduction (of channel attention)."""
        super().__init__()
        self.convolution = nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1)
        self.normalization = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU()
        self.downsample = nn.MaxPool2d(2, 2)
        self.channel_attention = ChannelAttention(output_channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        """(B, in, H, W) -> (B, out, H/2, W/2) with attention applied."""
        x = self.convolution(x)
        x = self.normalization(x)
        x = self.relu(x)
        x = self.downsample(x)
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class CNN_Attention(nn.Module):
    """CNN with 5 attention (CBAM) blocks plus the shared head."""

    def __init__(self, num_classes=10):
        """Args: num_classes -- number of output classes."""
        super().__init__()
        self.features = nn.Sequential(
            ConvAttentionBlock(3, 32),
            ConvAttentionBlock(32, 64),
            ConvAttentionBlock(64, 128),
            ConvAttentionBlock(128, 256),
            ConvAttentionBlock(256, 512),
        )
        self.classifier = _build_head(512, num_classes)

    def forward(self, x):
        """(B, 3, 224, 224) -> (B, num_classes)."""
        return self.classifier(self.features(x))


def _build_head(feat_dim, num_classes):
    """Classification head shared by the three custom CNNs.

    Args:
        feat_dim: channels of the feature map fed into the head.
        num_classes: number of output classes.

    Returns:
        nn.Sequential: AdaptiveAvgPool -> Flatten -> Linear -> ReLU -> Dropout -> Linear.
    """
    return nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)),   # (B, C, H, W) -> (B, C, 1, 1)
        nn.Flatten(),                   # -> (B, C)
        nn.Linear(feat_dim, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes),
    )
