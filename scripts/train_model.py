"""
Advanced MNIST Training & Benchmarking Pipeline.

Trains and compares three neural architectures plus a soft-voting ensemble:
  1. Deep MLP (dense baseline)          -> models/mlp_model.keras
  2. Baseline CNN (existing 2-conv CNN) -> models/digit_model.keras
  3. Advanced CNN (BN + GAP + Aug)      -> models/advanced_cnn.keras
  4. Soft-Voting Ensemble (combined)    -> computed at inference time

Exports evaluation artifacts:
  - models/metrics.json           (metrics, histories, confusion matrices, per-class report)
  - models/error_samples.json     (misclassified test examples for Error Analysis UI)
  - static/samples/               (curated sample test digits for one-click web testing)
  - screenshots/*.png             (publication-quality matplotlib charts)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# Paths & reproducibility
# ---------------------------------------------------------------------------

SEED = 42
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
SCREENSHOT_DIR = ROOT / "screenshots"
SAMPLES_DIR = ROOT / "static/samples"

MODEL_DIR.mkdir(exist_ok=True)
SCREENSHOT_DIR.mkdir(exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_MODEL_PATH = MODEL_DIR / "digit_model.keras"
ADVANCED_MODEL_PATH = MODEL_DIR / "advanced_cnn.keras"
MLP_MODEL_PATH = MODEL_DIR / "mlp_model.keras"
METRICS_PATH = MODEL_DIR / "metrics.json"
ERROR_SAMPLES_PATH = MODEL_DIR / "error_samples.json"


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_mnist_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST from local CSV cache if available, otherwise download via Keras."""
    train_csv = DATASET_DIR / "mnist_train.csv"
    test_csv = DATASET_DIR / "mnist_test.csv"

    if train_csv.exists() and test_csv.exists():
        print(f"Loading MNIST from local CSVs ({train_csv}, {test_csv})...")
        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)
        y_train = train_df["label"].to_numpy(dtype=np.int32)
        x_train = train_df.drop(columns=["label"]).to_numpy(dtype=np.float32).reshape(-1, 28, 28, 1) / 255.0
        y_test = test_df["label"].to_numpy(dtype=np.int32)
        x_test = test_df.drop(columns=["label"]).to_numpy(dtype=np.float32).reshape(-1, 28, 28, 1) / 255.0
    else:
        print("Local CSVs not found; downloading MNIST via tf.keras.datasets...")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
        x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)
        y_train = y_train.astype(np.int32)
        y_test = y_test.astype(np.int32)

    print(f"Dataset loaded -> Train: {x_train.shape}, Test: {x_test.shape}")
    return x_train, y_train, x_test, y_test


def array_to_data_url(img_28: np.ndarray, scale: int = 4) -> str:
    """Convert a (28, 28) float [0,1] array into a crisp base64 PNG data URL."""
    uint8 = np.clip(img_28 * 255.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(uint8, mode="L")
    if scale > 1:
        pil = pil.resize((28 * scale, 28 * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# Model Builders (Functional API for clean Grad-CAM inspection)
# ---------------------------------------------------------------------------

def build_mlp_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(28, 28, 1), name="image_input")
    x = tf.keras.layers.Flatten(name="flatten")(inputs)
    x = tf.keras.layers.Dense(256, use_bias=False, name="dense_1")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_1")(x)
    x = tf.keras.layers.Activation("relu", name="relu_1")(x)
    x = tf.keras.layers.Dropout(0.30, name="dropout_1")(x)

    x = tf.keras.layers.Dense(128, use_bias=False, name="dense_2")(x)
    x = tf.keras.layers.BatchNormalization(name="bn_2")(x)
    x = tf.keras.layers.Activation("relu", name="relu_2")(x)
    x = tf.keras.layers.Dropout(0.25, name="dropout_2")(x)

    outputs = tf.keras.layers.Dense(10, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="deep_mlp")


def build_baseline_cnn() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(28, 28, 1), name="image_input")
    x = tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation="relu", name="conv2d")(inputs)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d")(x)
    x = tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu", name="conv2d_1")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="max_pooling2d_1")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="dense_1")(x)
    return tf.keras.Model(inputs, outputs, name="baseline_cnn")


def build_advanced_cnn_core() -> tf.keras.Model:
    """Clean inference CNN (no augmentation layers) with BatchNorm, SpatialDropout & GAP."""
    inputs = tf.keras.Input(shape=(28, 28, 1), name="image_input")

    # Block 1: 28x28 -> 14x14
    x = tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False, name="b1_conv1")(inputs)
    x = tf.keras.layers.BatchNormalization(name="b1_bn1")(x)
    x = tf.keras.layers.Activation("relu", name="b1_relu1")(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False, name="b1_conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="b1_bn2")(x)
    x = tf.keras.layers.Activation("relu", name="b1_relu2")(x)
    x = tf.keras.layers.MaxPooling2D(2, name="b1_pool")(x)
    x = tf.keras.layers.SpatialDropout2D(0.12, name="b1_drop")(x)

    # Block 2: 14x14 -> 7x7
    x = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False, name="b2_conv1")(x)
    x = tf.keras.layers.BatchNormalization(name="b2_bn1")(x)
    x = tf.keras.layers.Activation("relu", name="b2_relu1")(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False, name="b2_conv2")(x)
    x = tf.keras.layers.BatchNormalization(name="b2_bn2")(x)
    x = tf.keras.layers.Activation("relu", name="b2_relu2")(x)
    x = tf.keras.layers.MaxPooling2D(2, name="b2_pool")(x)
    x = tf.keras.layers.SpatialDropout2D(0.18, name="b2_drop")(x)

    # Block 3: 7x7 semantic feature map (target for Grad-CAM)
    x = tf.keras.layers.Conv2D(96, 3, padding="same", use_bias=False, name="gradcam_conv")(x)
    x = tf.keras.layers.BatchNormalization(name="b3_bn")(x)
    x = tf.keras.layers.Activation("relu", name="gradcam_relu")(x)

    # Global Average Pooling + compact dense head
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(96, use_bias=False, name="head_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.Activation("relu", name="head_relu")(x)
    x = tf.keras.layers.Dropout(0.30, name="head_drop")(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="predictions")(x)

    return tf.keras.Model(inputs, outputs, name="advanced_cnn")


def build_augmented_dataset(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 128,
) -> tf.data.Dataset:
    """Create a fast augmented tf.data pipeline for real-world handwriting robustness."""
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.045, fill_mode="constant", fill_value=0.0),
        tf.keras.layers.RandomTranslation(0.065, 0.065, fill_mode="constant", fill_value=0.0),
        tf.keras.layers.RandomZoom((-0.08, 0.08), fill_mode="constant", fill_value=0.0),
    ])

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    ds = ds.shuffle(buffer_size=min(len(x), 20000), seed=SEED)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda imgs, labels: (augment(imgs, training=True), labels), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def measure_latency_ms(model: tf.keras.Model, x_sample: np.ndarray, runs: int = 15) -> float:
    """Measure median single-image inference latency in milliseconds."""
    single = x_sample[:1]
    # Warm-up
    for _ in range(3):
        _ = model(single, training=False)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(single, training=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 2)


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    loss_value: float | None = None,
) -> dict[str, Any]:
    """Compute comprehensive classification metrics from predicted probabilities."""
    preds = np.argmax(probs, axis=1)
    accuracy = float(np.mean(preds == y_true))
    if loss_value is None:
        eps = 1e-7
        p_true = np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)
        loss_value = float(-np.mean(np.log(p_true)))

    cm = confusion_matrix(y_true, preds).tolist()
    report = classification_report(y_true, preds, output_dict=True, zero_division=0)
    per_class = []
    for d in range(10):
        row = report[str(d)]
        per_class.append({
            "digit": d,
            "precision": round(float(row["precision"]), 4),
            "recall": round(float(row["recall"]), 4),
            "f1": round(float(row["f1-score"]), 4),
            "support": int(row["support"]),
        })

    return {
        "accuracy": round(accuracy * 100.0, 2),
        "error_rate": round((1.0 - accuracy) * 100.0, 2),
        "errors_count": int(np.sum(preds != y_true)),
        "test_samples": int(len(y_true)),
        "loss": round(float(loss_value), 4),
        "macro_precision": round(float(precision_score(y_true, preds, average="macro")), 4),
        "macro_recall": round(float(recall_score(y_true, preds, average="macro")), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def extract_layer_summary(model: tf.keras.Model) -> list[dict[str, Any]]:
    """Return a clean JSON-serializable summary of model layers."""
    summary = []
    for layer in model.layers:
        out_shape = getattr(layer, "output_shape", None)
        if out_shape is None:
            try:
                out_shape = layer.output.shape
            except Exception:
                out_shape = None
        if isinstance(out_shape, (tuple, list)):
            shape_str = str(tuple(out_shape))
        elif out_shape is not None:
            shape_str = str(tuple(out_shape))
        else:
            shape_str = "-"
        summary.append({
            "name": layer.name,
            "type": layer.__class__.__name__,
            "output_shape": shape_str,
            "params": int(layer.count_params()),
        })
    return summary


# ---------------------------------------------------------------------------
# Plotting & sample generation
# ---------------------------------------------------------------------------

def save_training_history_plot(histories: dict[str, dict[str, list[float]]]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    palette = {
        "advanced_cnn": ("#4f46e5", "Advanced CNN"),
        "baseline_cnn": ("#0ea5e9", "Baseline CNN"),
        "deep_mlp": ("#f59e0b", "Deep MLP"),
    }

    for key, hist in histories.items():
        if not hist:
            continue
        color, label = palette.get(key, ("#64748b", key))
        epochs = range(1, len(hist["accuracy"]) + 1)
        ax1.plot(epochs, [v * 100 for v in hist["val_accuracy"]], label=f"{label} (Val)", color=color, linewidth=2.2)
        ax1.plot(epochs, [v * 100 for v in hist["accuracy"]], label=f"{label} (Train)", color=color, linewidth=1.2, linestyle="--", alpha=0.65)
        ax2.plot(epochs, hist["val_loss"], label=f"{label} (Val)", color=color, linewidth=2.2)
        ax2.plot(epochs, hist["loss"], label=f"{label} (Train)", color=color, linewidth=1.2, linestyle="--", alpha=0.65)

    ax1.set_title("Validation & Training Accuracy", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.35)

    ax2.set_title("Validation & Training Loss", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(SCREENSHOT_DIR / "training_history.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(cm: list[list[int]], title: str, filename: str) -> None:
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=150)
    ax.grid(False)
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    thresh = arr.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(
                j, i, str(arr[i, j]),
                ha="center", va="center",
                color="white" if arr[i, j] > thresh else "#0f172a",
                fontsize=9, fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(SCREENSHOT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison_plot(models_meta: dict[str, dict[str, Any]]) -> None:
    names = []
    accs = []
    errors = []
    colors = ["#f59e0b", "#0ea5e9", "#6366f1", "#10b981"]

    for key in ["deep_mlp", "baseline_cnn", "advanced_cnn", "ensemble"]:
        if key in models_meta:
            names.append(models_meta[key]["display_name"])
            accs.append(models_meta[key]["accuracy"])
            errors.append(models_meta[key]["errors_count"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

    bars1 = ax1.bar(names, accs, color=colors[: len(names)], width=0.58, edgecolor="none")
    ax1.set_ylim(max(95.0, min(accs) - 1.2), 100.0)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Model Accuracy Comparison (MNIST 10k Test)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.35)
    for bar, val in zip(bars1, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    bars2 = ax2.bar(names, errors, color=colors[: len(names)], width=0.58, edgecolor="none")
    ax2.set_ylabel("Misclassified Samples (out of 10,000)")
    ax2.set_title("Total Error Count (Lower is Better)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.35)
    for bar, val in zip(bars2, errors):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 3, f"{val}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelsize=9)

    fig.tight_layout()
    fig.savefig(SCREENSHOT_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def export_sample_digits(x_test: np.ndarray, y_test: np.ndarray) -> list[dict[str, Any]]:
    """Save one crisp sample per digit (0-9) into static/samples/ for instant testing."""
    manifest = []
    for d in range(10):
        indices = np.where(y_test == d)[0]
        chosen = int(indices[0])
        img_uint8 = np.clip(x_test[chosen, :, :, 0] * 255.0, 0, 255).astype(np.uint8)
        pil = Image.fromarray(img_uint8, mode="L").resize((140, 140), Image.Resampling.NEAREST)
        filename = f"sample_{d}.png"
        pil.save(SAMPLES_DIR / filename)
        manifest.append({
            "digit": d,
            "filename": filename,
            "url": f"/static/samples/{filename}",
            "test_index": chosen,
        })
    return manifest


def export_error_samples(
    x_test: np.ndarray,
    y_test: np.ndarray,
    probs: np.ndarray,
    max_items: int = 24,
) -> list[dict[str, Any]]:
    """Export top interesting misclassified digits for the Error Analysis gallery."""
    preds = np.argmax(probs, axis=1)
    wrong_idx = np.where(preds != y_test)[0]
    # Sort by highest wrong confidence (most informative failures!)
    conf = np.max(probs[wrong_idx], axis=1)
    order = np.argsort(-conf)[:max_items]

    samples = []
    for idx in wrong_idx[order]:
        p = probs[idx]
        pred_digit = int(preds[idx])
        true_digit = int(y_test[idx])
        samples.append({
            "test_index": int(idx),
            "true_label": true_digit,
            "predicted_label": pred_digit,
            "confidence": round(float(p[pred_digit]) * 100.0, 2),
            "true_prob": round(float(p[true_digit]) * 100.0, 2),
            "image": array_to_data_url(x_test[idx, :, :, 0], scale=3),
            "probs": [round(float(v), 4) for v in p],
        })
    return samples


# ---------------------------------------------------------------------------
# Main training flow
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark MNIST models.")
    parser.add_argument("--advanced-epochs", type=int, default=10, help="Epochs for Advanced CNN")
    parser.add_argument("--mlp-epochs", type=int, default=8, help="Epochs for Deep MLP")
    parser.add_argument("--retrain-baseline", action="store_true", help="Retrain Baseline CNN even if file exists")
    args = parser.parse_args()

    t_start = time.time()
    x_train, y_train, x_test, y_test = load_mnist_data()

    # Deterministic 90/10 train/validation split
    val_size = 6000
    x_val, y_val = x_train[-val_size:], y_train[-val_size:]
    x_tr, y_tr = x_train[:-val_size], y_train[:-val_size]

    histories: dict[str, dict[str, list[float]]] = {}
    all_probs: dict[str, np.ndarray] = {}
    models_meta: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. Deep MLP (fast dense comparison baseline)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("1/3  Training Deep MLP Baseline")
    print("=" * 60)
    mlp = build_mlp_model()
    mlp.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    mlp_hist = mlp.fit(
        x_tr, y_tr,
        epochs=args.mlp_epochs,
        batch_size=128,
        validation_data=(x_val, y_val),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        ],
        verbose=1,
    )
    mlp_train_time = round(time.time() - t0, 1)
    mlp.save(MLP_MODEL_PATH)
    mlp_loss, _ = mlp.evaluate(x_test, y_test, verbose=0)
    mlp_probs = mlp.predict(x_test, verbose=0)
    all_probs["deep_mlp"] = mlp_probs
    histories["deep_mlp"] = {k: [round(float(v), 5) for v in vals] for k, vals in mlp_hist.history.items()}

    mlp_metrics = evaluate_predictions(y_test, mlp_probs, float(mlp_loss))
    models_meta["deep_mlp"] = {
        "id": "deep_mlp",
        "display_name": "Deep MLP",
        "description": "Two-hidden-layer dense neural network (256→128) with BatchNorm and Dropout.",
        "file": MLP_MODEL_PATH.name,
        "supports_gradcam": False,
        "params": int(mlp.count_params()),
        "size_mb": round(MLP_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        "train_seconds": mlp_train_time,
        "latency_ms": measure_latency_ms(mlp, x_test),
        "architecture": extract_layer_summary(mlp),
        **mlp_metrics,
    }
    print(f"Deep MLP -> Accuracy: {mlp_metrics['accuracy']:.2f}% | Errors: {mlp_metrics['errors_count']} | Time: {mlp_train_time}s")

    # ------------------------------------------------------------------
    # 2. Baseline CNN (keep existing digit_model.keras or train fresh)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("2/3  Evaluating Baseline CNN (digit_model.keras)")
    print("=" * 60)
    if BASELINE_MODEL_PATH.exists() and not args.retrain_baseline:
        print(f"Loading existing baseline model from {BASELINE_MODEL_PATH}...")
        baseline_cnn = tf.keras.models.load_model(BASELINE_MODEL_PATH)
        base_train_time = None
    else:
        baseline_cnn = build_baseline_cnn()
        baseline_cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        t0 = time.time()
        base_hist = baseline_cnn.fit(
            x_tr, y_tr,
            epochs=8,
            batch_size=128,
            validation_data=(x_val, y_val),
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
            verbose=1,
        )
        base_train_time = round(time.time() - t0, 1)
        baseline_cnn.save(BASELINE_MODEL_PATH)
        histories["baseline_cnn"] = {k: [round(float(v), 5) for v in vals] for k, vals in base_hist.history.items()}

    base_loss, _ = baseline_cnn.evaluate(x_test, y_test, verbose=0)
    base_probs = baseline_cnn.predict(x_test, verbose=0)
    all_probs["baseline_cnn"] = base_probs
    base_metrics = evaluate_predictions(y_test, base_probs, float(base_loss))
    models_meta["baseline_cnn"] = {
        "id": "baseline_cnn",
        "display_name": "Baseline CNN",
        "description": "Original 2-layer convolutional network (32→64 filters, Dense 64, Dropout 0.3).",
        "file": BASELINE_MODEL_PATH.name,
        "supports_gradcam": True,
        "gradcam_layer": "conv2d_1",
        "params": int(baseline_cnn.count_params()),
        "size_mb": round(BASELINE_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        "train_seconds": base_train_time,
        "latency_ms": measure_latency_ms(baseline_cnn, x_test),
        "architecture": extract_layer_summary(baseline_cnn),
        **base_metrics,
    }
    print(f"Baseline CNN -> Accuracy: {base_metrics['accuracy']:.2f}% | Errors: {base_metrics['errors_count']}")

    # ------------------------------------------------------------------
    # 3. Advanced CNN (BatchNorm + SpatialDropout + GAP + Augmentation)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("3/3  Training Advanced CNN (BN + GAP + Data Augmentation)")
    print("=" * 60)
    adv_cnn = build_advanced_cnn_core()
    adv_cnn.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    adv_cnn.summary()

    train_ds = build_augmented_dataset(x_tr, y_tr, batch_size=128)
    t0 = time.time()
    adv_hist = adv_cnn.fit(
        train_ds,
        epochs=args.advanced_epochs,
        validation_data=(x_val, y_val),
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True, mode="max"),
            tf.keras.callbacks.ModelCheckpoint(filepath=str(ADVANCED_MODEL_PATH), monitor="val_accuracy", save_best_only=True, mode="max"),
        ],
        verbose=1,
    )
    adv_train_time = round(time.time() - t0, 1)
    # Reload best checkpoint weights to guarantee peak validation model is evaluated & saved
    adv_cnn = tf.keras.models.load_model(ADVANCED_MODEL_PATH)
    adv_loss, _ = adv_cnn.evaluate(x_test, y_test, verbose=0)
    adv_probs = adv_cnn.predict(x_test, verbose=0)
    all_probs["advanced_cnn"] = adv_probs
    histories["advanced_cnn"] = {k: [round(float(v), 5) for v in vals] for k, vals in adv_hist.history.items()}

    adv_metrics = evaluate_predictions(y_test, adv_probs, float(adv_loss))
    models_meta["advanced_cnn"] = {
        "id": "advanced_cnn",
        "display_name": "Advanced CNN",
        "description": "Deep 3-block CNN with BatchNorm, SpatialDropout, Global Average Pooling, LR scheduling & geometric augmentation.",
        "file": ADVANCED_MODEL_PATH.name,
        "supports_gradcam": True,
        "gradcam_layer": "gradcam_conv",
        "params": int(adv_cnn.count_params()),
        "size_mb": round(ADVANCED_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        "train_seconds": adv_train_time,
        "latency_ms": measure_latency_ms(adv_cnn, x_test),
        "architecture": extract_layer_summary(adv_cnn),
        **adv_metrics,
    }
    print(f"Advanced CNN -> Accuracy: {adv_metrics['accuracy']:.2f}% | Errors: {adv_metrics['errors_count']} | Time: {adv_train_time}s")

    # ------------------------------------------------------------------
    # 4. Soft-Voting Ensemble (weighted toward stronger models)
    # ------------------------------------------------------------------
    weights = {"advanced_cnn": 0.55, "baseline_cnn": 0.30, "deep_mlp": 0.15}
    ens_probs = (
        weights["advanced_cnn"] * all_probs["advanced_cnn"]
        + weights["baseline_cnn"] * all_probs["baseline_cnn"]
        + weights["deep_mlp"] * all_probs["deep_mlp"]
    )
    ens_metrics = evaluate_predictions(y_test, ens_probs)
    models_meta["ensemble"] = {
        "id": "ensemble",
        "display_name": "Soft-Voting Ensemble",
        "description": "Weighted probability ensemble combining Advanced CNN (55%), Baseline CNN (30%), and Deep MLP (15%).",
        "file": None,
        "weights": weights,
        "supports_gradcam": True,
        "gradcam_layer": "gradcam_conv",
        "params": int(adv_cnn.count_params() + baseline_cnn.count_params() + mlp.count_params()),
        "size_mb": round(
            models_meta["advanced_cnn"]["size_mb"]
            + models_meta["baseline_cnn"]["size_mb"]
            + models_meta["deep_mlp"]["size_mb"],
            2,
        ),
        "train_seconds": None,
        "latency_ms": round(
            models_meta["advanced_cnn"]["latency_ms"]
            + models_meta["baseline_cnn"]["latency_ms"]
            + models_meta["deep_mlp"]["latency_ms"],
            2,
        ),
        "architecture": [],
        **ens_metrics,
    }
    print(f"\nSoft-Voting Ensemble -> Accuracy: {ens_metrics['accuracy']:.2f}% | Errors: {ens_metrics['errors_count']}")

    # ------------------------------------------------------------------
    # Save artifacts & visualizations
    # ------------------------------------------------------------------
    best_model_id = max(models_meta.keys(), key=lambda k: models_meta[k]["accuracy"])
    baseline_errors = max(1, models_meta["baseline_cnn"]["errors_count"])
    best_errors = models_meta[best_model_id]["errors_count"]
    error_reduction_pct = round(((baseline_errors - best_errors) / baseline_errors) * 100.0, 1)

    sample_manifest = export_sample_digits(x_test, y_test)
    error_samples = export_error_samples(x_test, y_test, ens_probs, max_items=24)

    metrics_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "name": "MNIST Handwritten Digits",
            "train_samples": int(len(x_tr)),
            "val_samples": int(len(x_val)),
            "test_samples": int(len(x_test)),
            "image_shape": [28, 28, 1],
            "classes": 10,
            "class_distribution_train": [int(np.sum(y_train == d)) for d in range(10)],
            "class_distribution_test": [int(np.sum(y_test == d)) for d in range(10)],
        },
        "best_model": best_model_id,
        "error_reduction_vs_baseline_pct": error_reduction_pct,
        "ensemble_weights": weights,
        "models": models_meta,
        "histories": histories,
        "samples": sample_manifest,
    }

    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    ERROR_SAMPLES_PATH.write_text(json.dumps(error_samples, indent=2), encoding="utf-8")

    save_training_history_plot(histories)
    save_confusion_matrix_plot(
        models_meta["ensemble"]["confusion_matrix"],
        f"MNIST Confusion Matrix — Ensemble ({models_meta['ensemble']['accuracy']:.2f}%)",
        "confusion_matrix.png",
    )
    save_confusion_matrix_plot(
        models_meta["advanced_cnn"]["confusion_matrix"],
        f"MNIST Confusion Matrix — Advanced CNN ({models_meta['advanced_cnn']['accuracy']:.2f}%)",
        "confusion_matrix_advanced.png",
    )
    save_model_comparison_plot(models_meta)

    total_time = round(time.time() - t_start, 1)
    print("\n" + "=" * 60)
    print(f"Benchmarking Complete in {total_time}s!")
    print(f"Best Model: {models_meta[best_model_id]['display_name']} ({models_meta[best_model_id]['accuracy']:.2f}%)")
    print(f"Error reduction vs Baseline CNN: {error_reduction_pct:+.1f}%")
    print(f"Saved metrics -> {METRICS_PATH}")
    print(f"Saved errors  -> {ERROR_SAMPLES_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
