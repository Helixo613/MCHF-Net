"""
Attention Modules for MCHF-Net

Implements Channel Attention (SE-Net style) and Spatial Attention (CBAM style)
for holographic feature fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Channel Attention Module (SE-Net style).

    Learns to weight different channels based on their importance.
    For MCHF-Net, this learns which holographic channel (Amplitude, Phase, Reconstructed)
    is most informative for each sample.

    Args:
        in_channels: Number of input channels
        reduction_ratio: Reduction ratio for the bottleneck (default: 16)
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            Channel attention weights [B, C, 1, 1]
        """
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return attention


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module (CBAM style).

    Learns to focus on particle regions and ignore water background.

    Args:
        kernel_size: Convolution kernel size (default: 7)
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()

        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            Spatial attention weights [B, 1, H, W]
        """
        # Channel-wise pooling
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # Concatenate and convolve
        concat = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(concat))

        return attention


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.

    Combines channel and spatial attention sequentially.

    Args:
        in_channels: Number of input channels
        reduction_ratio: Reduction ratio for channel attention
        kernel_size: Kernel size for spatial attention
    """

    def __init__(
        self,
        in_channels: int,
        reduction_ratio: int = 16,
        kernel_size: int = 7
    ):
        super().__init__()

        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            Attention-weighted features [B, C, H, W]
        """
        # Apply channel attention
        x = x * self.channel_attention(x)

        # Apply spatial attention
        x = x * self.spatial_attention(x)

        return x


class CrossChannelAttention(nn.Module):
    """
    Cross-Channel Attention for multi-channel holographic fusion.

    Learns relationships between different holographic channels
    (Amplitude, Phase, Reconstructed).

    Args:
        feat_dim: Feature dimension from each backbone
        num_channels: Number of holographic channels (default: 3)
    """

    def __init__(self, feat_dim: int, num_channels: int = 3):
        super().__init__()

        self.num_channels = num_channels
        self.feat_dim = feat_dim

        # Query, Key, Value projections for cross-attention
        self.query = nn.Linear(feat_dim, feat_dim)
        self.key = nn.Linear(feat_dim, feat_dim)
        self.value = nn.Linear(feat_dim, feat_dim)

        self.scale = feat_dim ** -0.5
        self.softmax = nn.Softmax(dim=-1)

        # Output projection
        self.out_proj = nn.Linear(feat_dim, feat_dim)

    def forward(self, features: list) -> torch.Tensor:
        """
        Args:
            features: List of [B, feat_dim] tensors, one per channel

        Returns:
            Fused features [B, feat_dim * num_channels]
        """
        B = features[0].shape[0]

        # Stack features [B, num_channels, feat_dim]
        x = torch.stack(features, dim=1)

        # Compute Q, K, V
        Q = self.query(x)  # [B, num_channels, feat_dim]
        K = self.key(x)
        V = self.value(x)

        # Attention scores
        scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale  # [B, num_channels, num_channels]
        attention = self.softmax(scores)

        # Apply attention
        out = torch.bmm(attention, V)  # [B, num_channels, feat_dim]
        out = self.out_proj(out)

        # Flatten for output
        return out.reshape(B, -1)
