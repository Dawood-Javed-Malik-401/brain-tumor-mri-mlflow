"""PyTorch model definitions for 4-class Brain Tumor MRI classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_DISPLAY = {
    "glioma": {
        "title": "Glioma",
        "badge": "Tumor Detected",
        "severity": "high",
        "summary": (
            "Originates in glial cells within the brain or spinal cord. Typically appears "
            "as an infiltrative mass with irregular borders on T1-weighted contrast MRI."
        ),
    },
    "meningioma": {
        "title": "Meningioma",
        "badge": "Tumor Detected",
        "severity": "medium",
        "summary": (
            "Arises from the meninges surrounding the brain and spinal cord. Often presents "
            "as a well-circumscribed, brightly enhancing dural-based mass."
        ),
    },
    "notumor": {
        "title": "No Tumor",
        "badge": "Clear Scan",
        "severity": "low",
        "summary": (
            "No focal tumor mass pattern detected by the classifier. Always verify with "
            "a qualified radiologist for clinical interpretation."
        ),
    },
    "pituitary": {
        "title": "Pituitary Tumor",
        "badge": "Tumor Detected",
        "severity": "medium",
        "summary": (
            "Growth located in the pituitary gland at the base of the brain (sellar region). "
            "Usually benign but can affect hormone regulation or optic nerves."
        ),
    },
}


class SimpleCNN(nn.Module):
    """Lightweight 4-block CNN baseline trained from scratch."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4: 28 -> 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_resnet18(
    num_classes: int = 4,
    dropout: float = 0.3,
    unfreeze_layer4: bool = True,
    pretrained: bool = True,
) -> nn.Module:
    """Build ImageNet-pretrained ResNet18 with configurable fine-tuning."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    # Freeze backbone first
    for param in model.parameters():
        param.requires_grad = False

    # Optionally unfreeze final residual stage for domain adaptation to MRI scans
    if unfreeze_layer4:
        for layer in (model.layer3, model.layer4):
            for param in layer.parameters():
                param.requires_grad = True

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
