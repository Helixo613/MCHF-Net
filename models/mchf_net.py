"""
Multi-Channel Holographic Fusion Network (MCHF-Net)

Architecture for microplastic detection using holographic image triplets.
Exploits all three holographic channels (Amplitude, Phase, Reconstructed)
with attention-based fusion.
"""

import torch
import torch.nn as nn
import timm
from typing import Tuple, Optional

from .attention import ChannelAttention, SpatialAttention, CBAM


class MCHFNet(nn.Module):
    """
    Multi-Channel Holographic Fusion Network.

    Architecture:
    - 3 parallel EfficientNet backbones (one per channel)
    - Channel attention for learning channel importance
    - Spatial attention for focusing on particle regions
    - Classification head with confidence estimation

    Args:
        backbone: Backbone architecture name (default: 'efficientnet_b3')
        num_classes: Number of output classes (default: 2)
        pretrained: Whether to use pretrained weights (default: True)
        dropout: Dropout rate (default: 0.3)
        use_confidence: Whether to output confidence scores (default: True)
    """

    def __init__(
        self,
        backbone: str = 'efficientnet_b3',
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
        use_confidence: bool = True
    ):
        super().__init__()

        self.num_classes = num_classes
        self.use_confidence = use_confidence

        # Create 3 parallel backbones for each holographic channel
        self.amp_backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            global_pool=''
        )
        self.phase_backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            global_pool=''
        )
        self.recon_backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            global_pool=''
        )

        # Get feature dimension from backbone
        self.feat_dim = self._get_feat_dim(backbone)
        self.fused_dim = self.feat_dim * 3

        # Channel Attention Module (SE-Net style)
        self.channel_attention = ChannelAttention(
            in_channels=self.fused_dim,
            reduction_ratio=16
        )

        # Spatial Attention Module (CBAM style)
        self.spatial_attention = SpatialAttention(kernel_size=7)

        # Global pooling and classification
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.fused_dim, num_classes)

        # Confidence estimation head
        if use_confidence:
            self.confidence_head = nn.Sequential(
                nn.Linear(self.fused_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(256, 1),
                nn.Sigmoid()
            )

        # Initialize weights
        self._init_weights()

    def _get_feat_dim(self, backbone: str) -> int:
        """Get feature dimension for different backbones."""
        feat_dims = {
            'efficientnet_b0': 1280,
            'efficientnet_b1': 1280,
            'efficientnet_b2': 1408,
            'efficientnet_b3': 1536,
            'efficientnet_b4': 1792,
            'efficientnet_b5': 2048,
            'resnet50': 2048,
            'resnet101': 2048,
            'mobilenetv2_100': 1280,
            'convnext_tiny': 768,
            'convnext_small': 768,
        }
        return feat_dims.get(backbone, 1536)

    def _init_weights(self):
        """Initialize weights for new layers."""
        for m in [self.fc]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.

        Args:
            x: Input tensor [B, 3, H, W] where channels are
               [Amplitude, Phase, Reconstructed]

        Returns:
            Tuple of (logits, confidence) where confidence is None
            if use_confidence=False
        """
        # Split input into separate channels
        amp = x[:, 0:1, :, :]    # [B, 1, H, W]
        phase = x[:, 1:2, :, :]  # [B, 1, H, W]
        recon = x[:, 2:3, :, :]  # [B, 1, H, W]

        # Extract features from each backbone
        feat_amp = self.amp_backbone(amp)       # [B, feat_dim, H', W']
        feat_phase = self.phase_backbone(phase)
        feat_recon = self.recon_backbone(recon)

        # Concatenate features along channel dimension
        feat_concat = torch.cat([feat_amp, feat_phase, feat_recon], dim=1)
        # [B, feat_dim*3, H', W']

        # Apply channel attention
        ch_att = self.channel_attention(feat_concat)
        feat_concat = feat_concat * ch_att

        # Apply spatial attention
        sp_att = self.spatial_attention(feat_concat)
        feat_concat = feat_concat * sp_att

        # Global average pooling
        feat_global = self.global_pool(feat_concat)  # [B, feat_dim*3, 1, 1]
        feat_global = feat_global.flatten(1)         # [B, feat_dim*3]

        # Dropout and classification
        feat_global = self.dropout(feat_global)
        logits = self.fc(feat_global)  # [B, num_classes]

        # Confidence estimation
        confidence = None
        if self.use_confidence:
            confidence = self.confidence_head(feat_global)  # [B, 1]

        return logits, confidence

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract fused features before classification.

        Useful for visualization and analysis.

        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            Fused features [B, feat_dim*3]
        """
        amp = x[:, 0:1, :, :]
        phase = x[:, 1:2, :, :]
        recon = x[:, 2:3, :, :]

        feat_amp = self.amp_backbone(amp)
        feat_phase = self.phase_backbone(phase)
        feat_recon = self.recon_backbone(recon)

        feat_concat = torch.cat([feat_amp, feat_phase, feat_recon], dim=1)
        ch_att = self.channel_attention(feat_concat)
        feat_concat = feat_concat * ch_att
        sp_att = self.spatial_attention(feat_concat)
        feat_concat = feat_concat * sp_att

        feat_global = self.global_pool(feat_concat).flatten(1)
        return feat_global

    def get_attention_maps(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get channel and spatial attention maps for visualization.

        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            Tuple of (channel_attention, spatial_attention)
        """
        amp = x[:, 0:1, :, :]
        phase = x[:, 1:2, :, :]
        recon = x[:, 2:3, :, :]

        feat_amp = self.amp_backbone(amp)
        feat_phase = self.phase_backbone(phase)
        feat_recon = self.recon_backbone(recon)

        feat_concat = torch.cat([feat_amp, feat_phase, feat_recon], dim=1)

        ch_att = self.channel_attention(feat_concat)
        feat_with_ch_att = feat_concat * ch_att
        sp_att = self.spatial_attention(feat_with_ch_att)

        return ch_att, sp_att


class MCHFNetLite(nn.Module):
    """
    Lightweight version of MCHF-Net using shared backbone.

    Uses a single backbone with early fusion instead of 3 parallel backbones.
    Significantly fewer parameters (~12M vs ~36M).

    Args:
        backbone: Backbone architecture name
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        dropout: Dropout rate
    """

    def __init__(
        self,
        backbone: str = 'efficientnet_b3',
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()

        # Single backbone with 3 input channels
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=3,
            num_classes=0,
            global_pool=''
        )

        # Get feature dimension
        feat_dims = {
            'efficientnet_b0': 1280,
            'efficientnet_b1': 1280,
            'efficientnet_b2': 1408,
            'efficientnet_b3': 1536,
            'efficientnet_b4': 1792,
        }
        self.feat_dim = feat_dims.get(backbone, 1536)

        # Attention modules
        self.cbam = CBAM(self.feat_dim, reduction_ratio=16, kernel_size=7)

        # Classification head
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Forward pass.

        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            Tuple of (logits, None)
        """
        features = self.backbone(x)
        features = self.cbam(features)
        features = self.global_pool(features).flatten(1)
        features = self.dropout(features)
        logits = self.fc(features)

        return logits, None


def create_model(
    model_type: str = 'mchf_net',
    backbone: str = 'efficientnet_b3',
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.3,
    use_confidence: bool = True
) -> nn.Module:
    """
    Factory function for creating models.

    Args:
        model_type: 'mchf_net' or 'mchf_net_lite'
        backbone: Backbone architecture
        num_classes: Number of classes
        pretrained: Use pretrained weights
        dropout: Dropout rate
        use_confidence: Include confidence head

    Returns:
        Model instance
    """
    if model_type == 'mchf_net':
        return MCHFNet(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            use_confidence=use_confidence
        )
    elif model_type == 'mchf_net_lite':
        return MCHFNetLite(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
