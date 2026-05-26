"""
U-Net for Breast Tumor Segmentation
Architecture: Encoder → Bottleneck → Decoder with skip connections

All models return a (seg_logit, cls_logit) tuple:
  seg_logit : [B, 1, H, W]  — binary tumour mask (pre-sigmoid)
  cls_logit : [B, 1]        — benign (0) / malignant (1) (pre-sigmoid)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────
# Building blocks
# ──────────────────────────────────────────────

class DoubleConv(nn.Module):
    """Two consecutive Conv2d → BN → ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int = None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """MaxPool2d(2) → DoubleConv (encoder step)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x):
        return self.pool_conv(x)


class ScaleAttentionBottleneck(nn.Module):
    """
    Dynamic multi-scale bottleneck:
    MaxPool → 3 scale branches → learned scale attention weights → weighted fusion.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        self.branch_5x5 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        self.branch_dilated = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        # Scale attention: learns weights for the 3 branches
        self.scale_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),              # [B, C, 1, 1]
            nn.Conv2d(out_ch, out_ch // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // 4, 3, kernel_size=1),  # [B, 3, 1, 1]
        )

        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.pool(x)

        x1 = self.branch_3x3(x)
        x2 = self.branch_5x5(x)
        x3 = self.branch_dilated(x)

        combined = x1 + x2 + x3
        weights = torch.softmax(self.scale_attention(combined), dim=1)

        w1 = weights[:, 0:1, :, :]
        w2 = weights[:, 1:2, :, :]
        w3 = weights[:, 2:3, :, :]

        return self.refine((w1 * x1) + (w2 * x2) + (w3 * x3))


class Up(nn.Module):
    """Upsample (bilinear) → concat skip → DoubleConv (decoder step)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, bilinear: bool = True):
        super().__init__()
        self.bilinear = bilinear
        if bilinear:
            self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch + skip_ch, out_ch, in_ch // 2)
        else:
            self.up   = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)

        # Pad if spatial dims differ (odd input sizes)
        dh = skip.size(2) - x.size(2)
        dw = skip.size(3) - x.size(3)
        if dh != 0 or dw != 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])

        return self.conv(torch.cat([skip, x], dim=1))


class OutConv(nn.Module):
    """1×1 Conv to map to output channels."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ──────────────────────────────────────────────
# U-Net
# ──────────────────────────────────────────────

class UNet(nn.Module):
    """
    Standard U-Net with 4 encoder / 4 decoder levels + classification head.

    Args:
        in_channels  : number of input channels (3 for RGB)
        out_channels : number of output channels (1 for binary mask)
        features     : base feature count, doubled at each encoder level
        bilinear     : use bilinear upsampling (True) or ConvTranspose (False)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: int = 64,
        bilinear: bool = True,
    ):
        super().__init__()
        f = features

        # Encoder
        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = Down(f,     f * 2)
        self.enc3 = Down(f * 2, f * 4)
        self.enc4 = Down(f * 4, f * 8)

        # Bottleneck
        self.bottleneck = Down(f * 8, f * 16)

        # Decoder
        self.dec4 = Up(f * 16, f * 8,  f * 8,  bilinear)
        self.dec3 = Up(f * 8,  f * 4,  f * 4,  bilinear)
        self.dec2 = Up(f * 4,  f * 2,  f * 2,  bilinear)
        self.dec1 = Up(f * 2,  f,      f,       bilinear)

        # Segmentation output
        self.out_conv = OutConv(f, out_channels)

        # Classification head (operates on bottleneck features)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(f * 16, 1),
        )

    @property
    def cam_layer(self) -> nn.Module:
        """Target layer for Grad-CAM: last Conv2d inside the bottleneck."""
        return self.bottleneck.pool_conv[1].block[3]

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        b  = self.bottleneck(s4)

        cls_logit = self.classifier(b)   # [B, 1]

        d4 = self.dec4(b,  s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return self.out_conv(d1), cls_logit   # ([B,1,H,W], [B,1])

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ──────────────────────────────────────────────
# Attention U-Net
# ──────────────────────────────────────────────

class AttentionGate(nn.Module):
    """Soft attention gate used in Attention U-Net."""

    def __init__(self, g_ch: int, x_ch: int, int_ch: int):
        super().__init__()
        self.Wg = nn.Sequential(
            nn.Conv2d(g_ch, int_ch, kernel_size=1, bias=True),
            nn.BatchNorm2d(int_ch),
        )
        self.Wx = nn.Sequential(
            nn.Conv2d(x_ch, int_ch, kernel_size=1, bias=True),
            nn.BatchNorm2d(int_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(int_ch, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = F.interpolate(self.Wg(g), size=x.shape[2:], mode="bilinear", align_corners=True)
        x1 = self.Wx(x)
        psi = self.psi(self.relu(g1 + x1))
        return x * psi


class AttentionUNet(nn.Module):
    """U-Net with attention gates on skip connections + classification head."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: int = 64,
        bilinear: bool = True,
    ):
        super().__init__()
        f = features

        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = Down(f,     f * 2)
        self.enc3 = Down(f * 2, f * 4)
        self.enc4 = Down(f * 4, f * 8)
        self.bottleneck = Down(f * 8, f * 16)

        self.att4 = AttentionGate(f * 16, f * 8,  f * 8)
        self.att3 = AttentionGate(f * 8,  f * 4,  f * 4)
        self.att2 = AttentionGate(f * 4,  f * 2,  f * 2)
        self.att1 = AttentionGate(f * 2,  f,       f)

        self.dec4 = Up(f * 16, f * 8,  f * 8,  bilinear)
        self.dec3 = Up(f * 8,  f * 4,  f * 4,  bilinear)
        self.dec2 = Up(f * 4,  f * 2,  f * 2,  bilinear)
        self.dec1 = Up(f * 2,  f,       f,       bilinear)

        self.out_conv = OutConv(f, out_channels)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(f * 16, 1),
        )

    @property
    def cam_layer(self) -> nn.Module:
        """Target layer for Grad-CAM: last Conv2d inside the bottleneck."""
        return self.bottleneck.pool_conv[1].block[3]

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        b  = self.bottleneck(s4)

        cls_logit = self.classifier(b)   # [B, 1]

        s4_att = self.att4(b,  s4)
        d4     = self.dec4(b,  s4_att)

        s3_att = self.att3(d4, s3)
        d3     = self.dec3(d4, s3_att)

        s2_att = self.att2(d3, s2)
        d2     = self.dec2(d3, s2_att)

        s1_att = self.att1(d2, s1)
        d1     = self.dec1(d2, s1_att)

        return self.out_conv(d1), cls_logit   # ([B,1,H,W], [B,1])

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ──────────────────────────────────────────────
# MAE U-Net (Multi-scale Attention Explainable)
# ──────────────────────────────────────────────

class MAEUNet(AttentionUNet):
    """
    MAE U-Net: Multi-scale Attention Explainable U-Net.
    Replaces the standard bottleneck with a dynamic ScaleAttentionBottleneck
    that fuses 3x3, 5x5, and dilated-3x3 receptive fields adaptively.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: int = 64,
        bilinear: bool = True,
    ):
        super().__init__(in_channels, out_channels, features, bilinear)
        f = features
        # Replace bottleneck with multi-scale version (same in/out channels)
        self.bottleneck = ScaleAttentionBottleneck(f * 8, f * 16)

    @property
    def cam_layer(self) -> nn.Module:
        """Target layer for Grad-CAM: Conv2d inside the refine block."""
        return self.bottleneck.refine[0]


# ──────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────

def build_model(model_name: str = "unet", **kwargs) -> nn.Module:
    models = {
        "unet":                      UNet,
        "attention_unet":            AttentionUNet,
        "mae_unet":                  MAEUNet,
        "attention_unet_multiscale": MAEUNet,   # alias for CLI compatibility
    }
    if model_name not in models:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(models)}")
    return models[model_name](**kwargs)
