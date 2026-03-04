"""
model.py — ConvNeXt V2 Model Definition
========================================
Defines the BanglaSignModel using ConvNeXt V2 Tiny backbone
with a custom classification head for Bangla sign language.

Usage:
    from model import get_model
    model = get_model(num_classes=46, pretrained=True)
"""

import torch
import torch.nn as nn

try:
    import timm
    USE_TIMM = True
except ImportError:
    USE_TIMM = False
    from torchvision import models


class BanglaSignModel(nn.Module):
    """
    Bangla Sign Language Recognition model.

    Architecture:
        - Backbone: ConvNeXt V2 Tiny (pretrained on ImageNet)
        - Head: LayerNorm → Linear(768→256) → GELU → Dropout → Linear(256→num_classes)

    The backbone can be frozen for initial training (transfer learning stage 1)
    and then unfrozen for full fine-tuning (stage 2).
    """

    def __init__(self, num_classes: int = 46, pretrained: bool = True, drop_rate: float = 0.3):
        super().__init__()
        self.num_classes = num_classes

        # Load ConvNeXt V2 Tiny backbone
        if USE_TIMM:
            # timm provides ConvNeXt V2 with FCMAE pretrained weights
            self.backbone = timm.create_model(
                "convnextv2_tiny.fcmae_ft_in22k_in1k",
                pretrained=pretrained,
                num_classes=0,  # Remove original classifier
                global_pool="avg",
            )
            in_features = self.backbone.num_features  # 768 for tiny
            print(f"✅ Loaded ConvNeXt V2 Tiny via timm (features: {in_features})")
        else:
            # Fallback: torchvision ConvNeXt Tiny (V1)
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base_model = models.convnext_tiny(weights=weights)
            # Remove the original classifier
            self.backbone = nn.Sequential(*list(base_model.children())[:-1])
            # Add global average pooling
            self.backbone.add_module("global_pool", nn.AdaptiveAvgPool2d(1))
            self.backbone.add_module("flatten", nn.Flatten(1))
            in_features = 768
            print(f"⚠️  timm not available. Using torchvision ConvNeXt Tiny V1 (features: {in_features})")

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(p=drop_rate),
            nn.Linear(256, num_classes),
        )

        # Initialize classifier weights
        self._init_classifier()

    def _init_classifier(self):
        """Initialize classifier head with proper weight init."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: backbone features → classifier."""
        features = self.backbone(x)
        if features.dim() > 2:
            features = features.flatten(1)
        logits = self.classifier(features)
        return logits

    def freeze_backbone(self):
        """Freeze all backbone parameters (for Stage 1 training)."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("🔒 Backbone frozen — only classifier head will be trained")

    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters (for Stage 2 fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("🔓 Backbone unfrozen — full model will be fine-tuned")

    def get_optimizer_param_groups(self, lr_backbone: float, lr_head: float):
        """
        Get parameter groups with different learning rates.
        Useful for discriminative fine-tuning.
        """
        return [
            {"params": self.backbone.parameters(), "lr": lr_backbone},
            {"params": self.classifier.parameters(), "lr": lr_head},
        ]


def get_model(
    num_classes: int = 46,
    pretrained: bool = True,
    drop_rate: float = 0.3,
) -> BanglaSignModel:
    """
    Factory function to create the model.

    Args:
        num_classes: Number of output classes (46 for full Bangla set).
        pretrained: Whether to load ImageNet pretrained weights.
        drop_rate: Dropout rate in classifier head.

    Returns:
        BanglaSignModel instance.
    """
    model = BanglaSignModel(
        num_classes=num_classes,
        pretrained=pretrained,
        drop_rate=drop_rate,
    )
    return model


# ──────────────────────────────────────────────
# CLI — model summary
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from utils import count_parameters

    print("=" * 60)
    print("  ConvNeXt V2 — Bangla Sign Language Model")
    print("=" * 60)

    model = get_model(num_classes=46, pretrained=True)

    # Parameter count
    count_parameters(model)

    # Test forward pass
    dummy = torch.randn(2, 3, 224, 224)
    output = model(dummy)
    print(f"\n🧪 Test forward pass:")
    print(f"   Input:  {dummy.shape}")
    print(f"   Output: {output.shape}")
    print(f"   ✅ Model is working correctly!")
