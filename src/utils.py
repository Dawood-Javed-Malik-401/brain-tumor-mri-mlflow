"""Evaluation metrics, matplotlib visualizers, seeding, and ONNX export."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    """Run evaluation and return accuracy, macro F1, per-class metrics, and confusion matrix."""
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro"))
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm,
        "report": report,
    }


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    out_path: str | Path,
    title: str = "Confusion Matrix (Held-Out Test Set)",
) -> Path:
    """Save a clean publication-style confusion matrix PNG."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=180)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    pretty = [c.replace("notumor", "No Tumor").title() for c in class_names]
    ticks = np.arange(len(pretty))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(pretty, fontsize=10, rotation=20, ha="right")
    ax.set_yticklabels(pretty, fontsize=10)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "#0f172a"
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def save_training_curves(
    history: dict[str, list[float]],
    out_path: str | Path,
    title: str = "ResNet18 Training & Validation Curves",
) -> Path:
    """Save loss and accuracy curves side by side."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=180)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    ax1.plot(epochs, history["train_loss"], marker="o", lw=2, color="#2563eb", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="s", lw=2, color="#f97316", label="Val Loss")
    ax1.set_title("Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(frameon=False)

    ax2.plot(
        epochs,
        [a * 100 for a in history["train_acc"]],
        marker="o",
        lw=2,
        color="#2563eb",
        label="Train Acc",
    )
    ax2.plot(
        epochs,
        [a * 100 for a in history["val_acc"]],
        marker="s",
        lw=2,
        color="#10b981",
        label="Val Acc",
    )
    ax2.set_title("Classification Accuracy (%)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 102)
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def export_to_onnx(model: nn.Module, out_path: str | Path) -> Path:
    """Export a PyTorch model to a single self-contained ONNX file for browser inference."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    dummy = torch.zeros((1, 3, 224, 224), dtype=torch.float32)

    export_kwargs = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    # Force legacy TorchScript ONNX exporter when available so weights stay inside one .onnx file
    try:
        torch.onnx.export(cpu_model, dummy, str(out), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(cpu_model, dummy, str(out), **export_kwargs)

    # Clean up any stray external data file if created
    ext_data = Path(f"{out}.data")
    if ext_data.exists():
        import onnx

        onnx_model = onnx.load(str(out), load_external_data=True)
        onnx.save_model(onnx_model, str(out), save_as_external_data=False)
        ext_data.unlink(missing_ok=True)

    size_mb = os.path.getsize(out) / (1024 * 1024)
    print(f"Exported single-file ONNX model to {out} ({size_mb:.2f} MB)")
    return out
