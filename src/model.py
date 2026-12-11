"""
model.py
--------
EfficientNet-B0 transfer-learning classifier for burn severity.

Two-phase training strategy (used by train.py):
  Phase 1: freeze the EfficientNet backbone, train only the new
           classification head — fast, prevents wrecking pretrained
           features with a randomly-initialized head's large early
           gradients.
  Phase 2: unfreeze the last few blocks and fine-tune end-to-end at a
           lower learning rate to adapt features to burn imagery.
"""

import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 3


def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module):
    """Freeze all layers except the classifier head (Phase 1)."""
    for name, param in model.named_parameters():
        param.requires_grad = "classifier" in name


def unfreeze_last_blocks(model: nn.Module, num_blocks: int = 2):
    """
    Unfreeze the classifier head plus the last `num_blocks` feature
    blocks for fine-tuning (Phase 2). EfficientNet-B0's `features` is
    a Sequential of 9 stages (index 0-8); we unfreeze the tail end.
    """
    for param in model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True

    total_stages = len(model.features)
    for stage_idx in range(total_stages - num_blocks, total_stages):
        for param in model.features[stage_idx].parameters():
            param.requires_grad = True


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = build_model()
    freeze_backbone(m)
    print(f"Phase 1 trainable params: {count_trainable_params(m):,}")
    unfreeze_last_blocks(m)
    print(f"Phase 2 trainable params: {count_trainable_params(m):,}")
