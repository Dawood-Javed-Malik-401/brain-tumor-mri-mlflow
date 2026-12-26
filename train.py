"""End-to-end training, Optuna tuning, MLflow 3.x tracking, and artifact bundling.

Usage:
    # Full Colab T4 GPU run (~6-10 min):
    python train.py --trials 6 --final-epochs 10

    # Quick local CPU smoke test (~30 sec):
    python train.py --smoke-test
"""

from __future__ import annotations

import os

# MLflow 3.x Windows compatibility baked in from Line 1
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import argparse
import copy
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
import torch.nn as nn

from src.data import create_dataloaders, export_sample_images
from src.model import CLASS_NAMES, SimpleCNN, build_resnet18, count_parameters
from src.utils import (
    evaluate_model,
    export_to_onnx,
    save_confusion_matrix,
    save_training_curves,
    seed_everything,
)

EXPERIMENT_NAME = "Brain_Tumor_MRI_Classification"
TRACKING_URI = "sqlite:///mlflow.db"
INPUT_EXAMPLE = np.zeros((1, 3, 224, 224), dtype=np.float32)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_mlflow() -> None:
    """Initialize portable SQLite MLflow backend + local mlartifacts folder."""
    mlflow.set_tracking_uri(TRACKING_URI)
    artifact_dir = Path("mlartifacts").resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if exp is None:
        mlflow.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=artifact_dir.as_uri(),
        )
    mlflow.set_experiment(EXPERIMENT_NAME)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * labels.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / max(1, total), correct / max(1, total)


def fit_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    optimizer_name: str = "AdamW",
    trial: optuna.Trial | None = None,
    log_mlflow: bool = True,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train a PyTorch model, track best validation checkpoint, and optionally prune via Optuna."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    params = [p for p in model.parameters() if p.requires_grad]

    if optimizer_name == "SGD":
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        val_res = evaluate_model(model, val_loader, device, CLASS_NAMES)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_res["loss"])
        history["val_acc"].append(val_res["accuracy"])

        if log_mlflow:
            mlflow.log_metrics(
                {
                    "train_loss": tr_loss,
                    "train_acc": tr_acc,
                    "val_loss": val_res["loss"],
                    "val_acc": val_res["accuracy"],
                    "val_macro_f1": val_res["macro_f1"],
                },
                step=epoch,
            )

        if val_res["macro_f1"] > best_val_f1:
            best_val_f1 = val_res["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}% | "
            f"val_acc={val_res['accuracy']*100:.2f}% val_f1={val_res['macro_f1']*100:.2f}%"
        )

        if trial is not None:
            trial.report(val_res["macro_f1"], step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    model.load_state_dict(best_state)
    return model, history, best_val_f1


def bundle_artifacts(zip_name: str = "artifacts.zip") -> Path:
    """Zip all outputs, MLflow store, trained weights, and web assets into one Colab download."""
    targets = [
        Path("mlflow.db"),
        Path("mlartifacts"),
        Path("models"),
        Path("outputs"),
        Path("web/model.onnx"),
        Path("web/metrics.json"),
        Path("web/assets"),
        Path("web/samples"),
        Path("src/model.py"),
        Path("train.py"),
    ]
    zip_path = Path(zip_name)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in targets:
            if not item.exists():
                continue
            if item.is_file():
                zf.write(item, arcname=item.as_posix())
            else:
                for sub in sorted(item.rglob("*")):
                    if sub.is_file():
                        zf.write(sub, arcname=sub.as_posix())
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nBundled {zip_path} ({size_mb:.2f} MB) — ready to download and extract locally.")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Brain Tumor MRI classifier with PyTorch + Optuna + MLflow.")
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--baseline-epochs", type=int, default=8)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--trial-epochs", type=int, default=4)
    parser.add_argument("--final-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="Fast CPU sanity run on a tiny subset.")
    args = parser.parse_args()

    if args.smoke_test:
        args.baseline_epochs = 1
        args.trials = 2
        args.trial_epochs = 1
        args.final_epochs = 1
        args.batch_size = 16

    start_time = time.time()
    seed_everything(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    Path("models").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("web/assets").mkdir(parents=True, exist_ok=True)

    setup_mlflow()

    num_workers = 2 if device.type == "cuda" else 0
    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=num_workers,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )
    export_sample_images(data_dir=args.data_dir, out_dir="web/samples")

    # ------------------------------------------------------------------
    # 1. Baseline: SimpleCNN
    # ------------------------------------------------------------------
    print("\n=== Stage 1: SimpleCNN Baseline ===")
    baseline_model = SimpleCNN(num_classes=len(class_names), dropout=0.3)
    baseline_params = count_parameters(baseline_model)

    with mlflow.start_run(run_name="SimpleCNN_Baseline"):
        mlflow.log_params(
            {
                "model_arch": "SimpleCNN",
                "epochs": args.baseline_epochs,
                "batch_size": args.batch_size,
                "lr": 1e-3,
                "weight_decay": 1e-4,
                "optimizer": "AdamW",
                "dropout": 0.3,
                "total_params": baseline_params["total"],
                "trainable_params": baseline_params["trainable"],
            }
        )
        baseline_model, base_hist, _ = fit_model(
            baseline_model,
            train_loader,
            val_loader,
            device=device,
            epochs=args.baseline_epochs,
            lr=1e-3,
            weight_decay=1e-4,
            optimizer_name="AdamW",
        )
        base_test = evaluate_model(baseline_model, test_loader, device, class_names)
        mlflow.log_metrics(
            {
                "test_accuracy": base_test["accuracy"],
                "test_macro_f1": base_test["macro_f1"],
                "test_loss": base_test["loss"],
            }
        )
        cm_base_path = save_confusion_matrix(
            base_test["confusion_matrix"],
            class_names,
            "outputs/confusion_matrix_simplecnn.png",
            title="SimpleCNN Baseline — Test Confusion Matrix",
        )
        mlflow.log_artifact(str(cm_base_path))
        mlflow.pytorch.log_model(
            copy.deepcopy(baseline_model).to("cpu").eval(),
            name="simplecnn_model",
            input_example=INPUT_EXAMPLE,
        )
        print(
            f"SimpleCNN Test Accuracy: {base_test['accuracy']*100:.2f}% | "
            f"Macro F1: {base_test['macro_f1']*100:.2f}%"
        )

    # ------------------------------------------------------------------
    # 2. Optuna Hyperparameter Tuning: ResNet18 Transfer Learning
    # ------------------------------------------------------------------
    print(f"\n=== Stage 2: Optuna Tuning ({args.trials} trials) ===")
    trial_records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        optimizer_name = trial.suggest_categorical("optimizer", ["AdamW"])
        unfreeze_layer4 = trial.suggest_categorical("unfreeze_layer4", [True])

        model = build_resnet18(
            num_classes=len(class_names),
            dropout=dropout,
            unfreeze_layer4=unfreeze_layer4,
            pretrained=True,
        )
        with mlflow.start_run(run_name=f"ResNet18_Optuna_Trial_{trial.number:02d}"):
            mlflow.log_params(
                {
                    "model_arch": "ResNet18",
                    "stage": "optuna_trial",
                    "trial_number": trial.number,
                    "epochs": args.trial_epochs,
                    "batch_size": args.batch_size,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "dropout": dropout,
                    "optimizer": optimizer_name,
                    "unfreeze_layer4": unfreeze_layer4,
                }
            )
            try:
                _, _, best_val_f1 = fit_model(
                    model,
                    train_loader,
                    val_loader,
                    device=device,
                    epochs=args.trial_epochs,
                    lr=lr,
                    weight_decay=weight_decay,
                    optimizer_name=optimizer_name,
                    trial=trial,
                )
            except optuna.TrialPruned:
                mlflow.set_tag("optuna_status", "PRUNED")
                raise

            mlflow.set_tag("optuna_status", "COMPLETE")
            mlflow.log_metric("best_val_macro_f1", best_val_f1)
            trial_records.append(
                {
                    "trial": trial.number,
                    "lr": round(lr, 6),
                    "weight_decay": round(weight_decay, 6),
                    "dropout": round(dropout, 3),
                    "optimizer": optimizer_name,
                    "unfreeze_layer4": unfreeze_layer4,
                    "val_macro_f1": round(best_val_f1, 4),
                }
            )
            return best_val_f1

    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=args.trials)
    best_params = study.best_trial.params
    print(f"Best Optuna Params: {best_params} (val_macro_f1={study.best_value:.4f})")

    # ------------------------------------------------------------------
    # 3. Final Model Training: ResNet18 with Best Optuna Hyperparameters
    # ------------------------------------------------------------------
    print("\n=== Stage 3: Final ResNet18 Training & MLflow Model Logging ===")
    final_model = build_resnet18(
        num_classes=len(class_names),
        dropout=best_params["dropout"],
        unfreeze_layer4=best_params["unfreeze_layer4"],
        pretrained=True,
    )
    final_params = count_parameters(final_model)

    with mlflow.start_run(run_name="ResNet18_Best_Final") as final_run:
        mlflow.log_params(
            {
                "model_arch": "ResNet18",
                "stage": "final_best",
                "epochs": args.final_epochs,
                "batch_size": args.batch_size,
                **best_params,
                "total_params": final_params["total"],
                "trainable_params": final_params["trainable"],
            }
        )
        final_model, final_hist, best_val_f1 = fit_model(
            final_model,
            train_loader,
            val_loader,
            device=device,
            epochs=args.final_epochs,
            lr=best_params["lr"],
            weight_decay=best_params["weight_decay"],
            optimizer_name=best_params["optimizer"],
        )

        final_test = evaluate_model(final_model, test_loader, device, class_names)
        mlflow.log_metrics(
            {
                "best_val_macro_f1": best_val_f1,
                "test_accuracy": final_test["accuracy"],
                "test_macro_f1": final_test["macro_f1"],
                "test_loss": final_test["loss"],
            }
        )

        cm_final_path = save_confusion_matrix(
            final_test["confusion_matrix"],
            class_names,
            "outputs/confusion_matrix_resnet18.png",
            title="ResNet18 (Optuna Tuned) — Test Confusion Matrix",
        )
        curves_path = save_training_curves(
            final_hist,
            "outputs/training_curves_resnet18.png",
            title="ResNet18 (Optuna Tuned) — Learning Curves",
        )
        shutil.copy2(cm_final_path, "web/assets/confusion_matrix_resnet18.png")
        shutil.copy2(cm_base_path, "web/assets/confusion_matrix_simplecnn.png")
        shutil.copy2(curves_path, "web/assets/training_curves_resnet18.png")

        report_path = Path("outputs/classification_report.json")
        report_path.write_text(json.dumps(final_test["report"], indent=2), encoding="utf-8")

        mlflow.log_artifact(str(cm_final_path))
        mlflow.log_artifact(str(curves_path))
        mlflow.log_artifact(str(report_path))

        # Log final PyTorch model on CPU with required input_example for MLflow 3.x
        cpu_final = copy.deepcopy(final_model).to("cpu").eval()
        mlflow.pytorch.log_model(
            cpu_final,
            name="final_resnet18_model",
            input_example=INPUT_EXAMPLE,
        )

        # Save local PyTorch checkpoint for offline CPU viva server
        torch.save(
            {
                "model_state_dict": cpu_final.state_dict(),
                "class_names": class_names,
                "best_params": best_params,
                "test_accuracy": final_test["accuracy"],
                "test_macro_f1": final_test["macro_f1"],
                "mlflow_run_id": final_run.info.run_id,
            },
            "models/best_resnet18.pt",
        )

        # Export single-file ONNX model for Vercel browser inference
        export_to_onnx(cpu_final, "web/model.onnx")

        # Write web/metrics.json so the Vercel & offline UI automatically show real results
        per_class_metrics = []
        for cls in class_names:
            row = final_test["report"][cls]
            per_class_metrics.append(
                {
                    "class": cls,
                    "precision": round(row["precision"], 4),
                    "recall": round(row["recall"], 4),
                    "f1": round(row["f1-score"], 4),
                    "support": int(row["support"]),
                }
            )

        web_metrics = {
            "trained": True,
            "dataset": "Masoud Nickparvar Brain Tumor MRI (7,200 scans, 4 classes)",
            "training_minutes": round((time.time() - start_time) / 60.0, 2),
            "baseline": {
                "name": "SimpleCNN (From Scratch)",
                "test_accuracy": round(base_test["accuracy"], 4),
                "test_macro_f1": round(base_test["macro_f1"], 4),
                "total_params": baseline_params["total"],
                "epochs": args.baseline_epochs,
            },
            "final": {
                "name": "ResNet18 (ImageNet + Optuna)",
                "test_accuracy": round(final_test["accuracy"], 4),
                "test_macro_f1": round(final_test["macro_f1"], 4),
                "total_params": final_params["total"],
                "trainable_params": final_params["trainable"],
                "epochs": args.final_epochs,
                "best_params": {
                    k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in best_params.items()
                },
            },
            "per_class": per_class_metrics,
            "optuna_trials": sorted(
                trial_records, key=lambda r: r["val_macro_f1"], reverse=True
            ),
        }
        Path("web/metrics.json").write_text(json.dumps(web_metrics, indent=2), encoding="utf-8")

        print(
            f"\nFinal ResNet18 Test Accuracy: {final_test['accuracy']*100:.2f}% | "
            f"Macro F1: {final_test['macro_f1']*100:.2f}%"
        )

    bundle_artifacts("artifacts.zip")


if __name__ == "__main__":
    main()
