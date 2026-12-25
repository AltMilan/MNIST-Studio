"""Validate dataset files, trained model artifacts, metrics JSON, and samples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED_FILES = [
    "dataset/mnist_train.csv",
    "dataset/mnist_test.csv",
    "models/advanced_cnn.keras",
    "models/digit_model.keras",
    "models/mlp_model.keras",
    "models/metrics.json",
    "models/error_samples.json",
    "requirements.txt",
    "server.py",
    "src/preprocessing.py",
    "src/ml_service.py",
    "scripts/train_model.py",
    "scripts/prepare_dataset.py",
    "scripts/capture_screenshots.py",
    "scripts/generate_project_report.py",
    "notebooks/MNIST_Digit_Recognition_Walkthrough.ipynb",
    "docs/MNIST_Studio_Project_Report.pdf",
    "static/index.html",
    "static/styles.css",
    "static/app.js",
]


def main() -> int:
    errors = []
    for rel in REQUIRED_FILES:
        p = Path(rel)
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty: {rel}")

    for d in range(10):
        sp = Path(f"static/samples/sample_{d}.png")
        if not sp.exists():
            errors.append(f"Missing sample image: {sp}")

    metrics_path = Path("models/metrics.json")
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        for model_id in ("deep_mlp", "baseline_cnn", "advanced_cnn", "ensemble"):
            if model_id not in m.get("models", {}):
                errors.append(f"metrics.json missing model entry: {model_id}")
            else:
                cm = m["models"][model_id].get("confusion_matrix", [])
                if len(cm) != 10 or any(len(row) != 10 for row in cm):
                    errors.append(f"Invalid confusion matrix for {model_id}")
        if m.get("dataset", {}).get("test_samples") != 10000:
            errors.append("Expected 10,000 test samples in metrics.json")

    err_path = Path("models/error_samples.json")
    if err_path.exists():
        items = json.loads(err_path.read_text(encoding="utf-8"))
        if not isinstance(items, list) or len(items) < 10:
            errors.append("Expected >= 10 error analysis samples in error_samples.json")

    if errors:
        print("[FAIL] Artifact validation found issues:")
        for e in errors:
            print("  -", e)
        return 1

    print("[PASS] All datasets, models, metrics, samples, and source files validated successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
