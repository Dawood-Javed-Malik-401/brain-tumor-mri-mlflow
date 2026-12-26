"""Offline local CPU server for the Jan 5 Viva (zero internet required).

Serves the clean web UI from ./web at http://127.0.0.1:8000 and handles
/api/predict directly with your local PyTorch ResNet18 model on CPU.

Usage:
    python local_server.py
"""

from __future__ import annotations

import io
import json
import mimetypes
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.data import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from src.model import CLASS_NAMES, build_resnet18

REPO_ROOT = Path(__file__).resolve().parent
WEB_DIR = REPO_ROOT / "web"
MODEL_PATH = REPO_ROOT / "models" / "best_resnet18.pt"

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

_MODEL: torch.nn.Module | None = None
_CLASS_NAMES = CLASS_NAMES


def load_local_model() -> torch.nn.Module | None:
    global _MODEL, _CLASS_NAMES
    if _MODEL is not None:
        return _MODEL
    if not MODEL_PATH.exists():
        return None

    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    params = ckpt.get("best_params", {})
    _CLASS_NAMES = ckpt.get("class_names", CLASS_NAMES)
    model = build_resnet18(
        num_classes=len(_CLASS_NAMES),
        dropout=float(params.get("dropout", 0.3)),
        unfreeze_layer4=bool(params.get("unfreeze_layer4", True)),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _MODEL = model
    print(f"Loaded local PyTorch model from {MODEL_PATH} (CPU ready)")
    return _MODEL


class VivaHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            model = load_local_model()
            self._send_json(
                {
                    "status": "ok",
                    "mode": "local_pytorch_cpu",
                    "model_loaded": model is not None,
                    "classes": _CLASS_NAMES,
                }
            )
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self._send_json({"error": "Not found"}, status=404)
            return

        model = load_local_model()
        if model is None:
            self._send_json(
                {"error": "models/best_resnet18.pt not found. Train on Colab and extract artifacts.zip."},
                status=503,
            )
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_bytes = self.rfile.read(content_length)
        if not raw_bytes:
            self._send_json({"error": "Empty image payload"}, status=400)
            return

        try:
            t0 = time.perf_counter()
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            tensor = EVAL_TRANSFORM(img).unsqueeze(0)
            with torch.no_grad():
                logits = model(tensor)
                probs = F.softmax(logits, dim=1)[0].tolist()
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            scores = [
                {"class": cls, "probability": float(p)}
                for cls, p in zip(_CLASS_NAMES, probs)
            ]
            scores.sort(key=lambda x: x["probability"], reverse=True)
            self._send_json(
                {
                    "prediction": scores[0]["class"],
                    "confidence": scores[0]["probability"],
                    "scores": scores,
                    "inference_ms": elapsed_ms,
                    "engine": "PyTorch CPU (Offline)",
                }
            )
        except Exception as exc:
            self._send_json({"error": f"Inference failed: {exc}"}, status=500)


def main() -> None:
    mimetypes.add_type("application/octet-stream", ".onnx")
    mimetypes.add_type("application/wasm", ".wasm")

    load_local_model()
    host, port = "127.0.0.1", 8000
    server = ThreadingHTTPServer((host, port), VivaHandler)
    print(f"\nNeuroScan AI Offline Viva Server running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
