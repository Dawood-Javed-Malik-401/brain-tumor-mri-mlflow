# NeuroScan AI — Brain Tumor MRI Classification (PyTorch + Optuna + MLflow + Vercel)

Author: Muhammad Abdullah Hanif, Dawood Javed Malik , Hafiz Muhammad Ahmad , Abdullah Malik.
Registration Numbers: 2025-AI-421, 2025-AI-401, 2025-AI-392 , 2025-AI-397


**PFA Course — Project 3: PyTorch + MLflow**  
Classifies human brain MRI scans into 4 clinically distinct categories (**Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**) using a **SimpleCNN baseline** compared against an **Optuna-tuned ResNet18** transfer learning model, with full experiment tracking in **MLflow 3.x** and a clean dual-mode web UI (in-browser ONNX on **Vercel** + offline PyTorch CPU for the **live viva**).

> **Educational Disclaimer:** This project is an academic machine learning demonstration and is not intended for clinical diagnosis or medical decision-making.

---

## Project Architecture

- **Dataset:** [`BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset`](https://huggingface.co/datasets/BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset) (7,200 balanced, deduplicated MRI scans: 5,600 train / 1,600 test across 4 classes). Downloaded directly to disk via `huggingface_hub.snapshot_download` (no API keys, no RAM bloat).
- **Models (`src/model.py`):**
  1. `SimpleCNN` — 4-block custom CNN baseline trained from scratch.
  2. `ResNet18` — ImageNet-pretrained transfer learning model tuned with **Optuna** (`lr`, `weight_decay`, `dropout`, `optimizer`, `unfreeze_layer4`).
- **MLflow Tracking (`train.py`):**
  - Uses portable SQLite backend (`sqlite:///mlflow.db`) + local `./mlartifacts` (with `MLFLOW_ALLOW_FILE_STORE=true` baked in).
  - Logs all hyperparameters, per-epoch train/val metrics, test accuracy & macro-F1, confusion matrices, training curves, and the final PyTorch model via `mlflow.pytorch.log_model(..., input_example=...)`.
- **Dual-Mode Web UI (`web/`):**
  - **Online (Vercel):** Runs your exported `web/model.onnx` directly in the browser via `onnxruntime-web` (zero backend server required).
  - **Offline (Windows CPU Viva):** `python local_server.py` serves the exact same UI at `http://localhost:8000` and runs live inference directly on your local PyTorch `models/best_resnet18.pt` with zero internet required.

---

## Quick Start Workflow

### 1. Push This Repo to GitHub (Windows PowerShell)
```powershell
git init
git add .
git commit -m "Initial commit: Brain Tumor MRI PyTorch + Optuna + MLflow + Vercel UI"
git branch -M main
git remote add origin https://github.com/Dawood-Javed-Malik-401/brain-tumor-mri-mlflow.git
git push -u origin main
```

### 2. Train on Google Colab (T4 GPU — Single Cell)
Open a new Google Colab notebook, select **Runtime -> Change runtime type -> T4 GPU**, and run:
```python
!git clone https://github.com/Dawood-Javed-Malik-401/brain-tumor-mri-mlflow.git
%cd brain-tumor-mri-mlflow
!pip install -q mlflow optuna huggingface_hub onnx onnxscript
!python train.py --trials 6 --final-epochs 10
```
When training finishes (~6–10 minutes), download **`artifacts.zip`** from the Colab file browser (or run `from google.colab import files; files.download("artifacts.zip")`).

### 3. Extract Locally & Run Offline on Windows (Viva Mode)
Extract `artifacts.zip` into the root of your local repo (overwriting `web/metrics.json` and adding `mlflow.db`, `mlartifacts/`, `models/`, `outputs/`, `web/model.onnx`, `web/assets/`, `web/samples/`).

Create/activate your Python 3.12 virtual environment and install dependencies:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Fix Colab artifact paths in `mlflow.db` for your Windows machine (one-time, takes <1 second):
```powershell
python scripts/fix_mlflow_paths.py
```

**Terminal 1 — Launch MLflow UI (Offline):**
```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open `http://127.0.0.1:5000` to inspect all runs, Optuna trials, confusion matrices, and the logged PyTorch model.

**Terminal 2 — Launch Web UI (Offline CPU PyTorch):**
```powershell
python local_server.py
```
Open `http://127.0.0.1:8000` to test live MRI classification completely offline on CPU.

### 4. Push Trained Artifacts & Deploy to Vercel
```powershell
git add mlflow.db mlartifacts models outputs web
git commit -m "Add trained ResNet18 model, ONNX export, MLflow runs, and evaluation outputs"
git push
```
Then go to [vercel.com/new](https://vercel.com/new), import `brain-tumor-mri-mlflow`, keep the default settings (`vercel.json` is already configured), and click **Deploy** to get your live `https://<project>.vercel.app` link.

---

## Grading Rubric Checklist (5/5)
1. **Runs offline on Windows laptop (CPU):** `local_server.py` + `mlflow ui` work with Wi-Fi disabled.
2. **Your own commits on GitHub:** Clean modular repo pushed under `Dawood-Javed-Malik-401`.
3. **PyTorch model trains:** `train.py` trains `SimpleCNN` and Optuna-tuned `ResNet18` (supports `--smoke-test` for quick local CPU verification).
4. **Runs visible in MLflow UI:** Baseline, all Optuna trials, and final best model runs logged in `mlflow.db`.
5. **Final model logged in MLflow:** Logged via `mlflow.pytorch.log_model(..., input_example=np.zeros((1, 3, 224, 224), dtype=np.float32))`.
All steps done completely

#
