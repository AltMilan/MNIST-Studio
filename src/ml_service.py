"""Inference engine, Soft-Voting Ensemble, and Grad-CAM explainability service."""

from __future__ import annotations

import json
import os
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image

from src.preprocessing import (
    image_to_data_url,
    load_image_from_bytes,
    preprocess_single_digit,
    segment_digits,
)

MODEL_DIR = Path("models")
METRICS_PATH = MODEL_DIR / "metrics.json"
ERROR_SAMPLES_PATH = MODEL_DIR / "error_samples.json"

DEFAULT_WEIGHTS = {
    "advanced_cnn": 0.55,
    "baseline_cnn": 0.30,
    "deep_mlp": 0.15,
}

MODEL_FILES = {
    "advanced_cnn": MODEL_DIR / "advanced_cnn.keras",
    "baseline_cnn": MODEL_DIR / "digit_model.keras",
    "deep_mlp": MODEL_DIR / "mlp_model.keras",
}

GRADCAM_LAYER_PREFS = {
    "advanced_cnn": "gradcam_conv",
    "baseline_cnn": "conv2d_1",
}


def _strip_newer_keras_compat_keys(obj: Any) -> Any:
    """Remove default/no-op config keys added in newer Keras 3.x releases."""
    if isinstance(obj, dict):
        cls_name = obj.get("class_name")
        cleaned = {k: _strip_newer_keras_compat_keys(v) for k, v in obj.items()}
        cfg = cleaned.get("config")
        if isinstance(cfg, dict):
            if cls_name == "Dense" and cfg.get("quantization_config") is None:
                cfg.pop("quantization_config", None)
            elif cls_name == "GlorotUniform":
                if cfg.get("input_axes") is None:
                    cfg.pop("input_axes", None)
                if cfg.get("output_axes") is None:
                    cfg.pop("output_axes", None)
            elif cls_name == "BatchNormalization" and cfg.get("renorm") is False:
                cfg.pop("renorm", None)
                if cfg.get("renorm_clipping") is None:
                    cfg.pop("renorm_clipping", None)
                cfg.pop("renorm_momentum", None)
        return cleaned
    if isinstance(obj, list):
        return [_strip_newer_keras_compat_keys(item) for item in obj]
    return obj


def _load_keras_model(path: Path) -> tf.keras.Model:
    """Load a .keras model, falling back cleanly when saved by a newer Keras 3.x version."""
    try:
        return tf.keras.models.load_model(path, compile=False)
    except (TypeError, ValueError) as primary_exc:
        if path.suffix != ".keras" or not zipfile.is_zipfile(path):
            raise
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                if "config.json" not in names or "model.weights.h5" not in names:
                    raise primary_exc
                config = json.loads(zf.read("config.json").decode("utf-8"))
                weights_bytes = zf.read("model.weights.h5")

            cleaned_config = _strip_newer_keras_compat_keys(config)
            model = tf.keras.models.model_from_json(json.dumps(cleaned_config))
            with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
                tmp.write(weights_bytes)
                tmp_path = Path(tmp.name)
            try:
                model.load_weights(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)

            print(
                f"[ml_service] Loaded {path.name} using Keras cross-version "
                "compatibility fallback (recommended: run with .venv)"
            )
            return model
        except Exception:
            raise primary_exc


def _apply_heatmap_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Fast numpy inferno/plasma-inspired colormap mapping [0, 1] -> RGB uint8."""
    v = np.clip(heatmap, 0.0, 1.0)
    # Piecewise linear stops: deep indigo -> blue -> teal -> amber -> bright coral/white
    stops = np.array([
        [0.00, 10, 12, 32],
        [0.25, 39, 55, 165],
        [0.50, 14, 165, 185],
        [0.75, 250, 188, 32],
        [1.00, 255, 72, 66],
    ], dtype=np.float32)

    r = np.interp(v, stops[:, 0], stops[:, 1])
    g = np.interp(v, stops[:, 0], stops[:, 2])
    b = np.interp(v, stops[:, 0], stops[:, 3])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _compute_entropy(probs: np.ndarray) -> tuple[float, float]:
    """Return (shannon_entropy_bits, normalized_uncertainty_pct)."""
    p = np.clip(probs, 1e-9, 1.0)
    entropy = float(-np.sum(p * np.log2(p)))
    max_entropy = float(np.log2(len(probs)))
    norm_pct = round(min(100.0, max(0.0, (entropy / max_entropy) * 100.0)), 1)
    return round(entropy, 3), norm_pct


class DigitRecognitionService:
    """Loads Keras models once and serves fast single, multi-digit, and batch predictions."""

    def __init__(self) -> None:
        self.models: dict[str, tf.keras.Model] = {}
        self.gradcam_models: dict[str, tf.keras.Model] = {}
        self.weights: dict[str, float] = dict(DEFAULT_WEIGHTS)
        self.metrics_cache: dict[str, Any] = {}
        self.error_samples_cache: list[dict[str, Any]] = []
        self._load_all()

    def _load_all(self) -> None:
        if METRICS_PATH.exists():
            try:
                self.metrics_cache = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
                w = self.metrics_cache.get("ensemble_weights")
                if isinstance(w, dict) and w:
                    self.weights = {k: float(v) for k, v in w.items()}
            except Exception as exc:
                print(f"[ml_service] Warning reading metrics.json: {exc}")

        if ERROR_SAMPLES_PATH.exists():
            try:
                self.error_samples_cache = json.loads(ERROR_SAMPLES_PATH.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[ml_service] Warning reading error_samples.json: {exc}")

        for model_id, path in MODEL_FILES.items():
            if not path.exists():
                continue
            try:
                model = _load_keras_model(path)
                # Warm up graph once so first live request is snappy
                dummy = np.zeros((1, 28, 28, 1), dtype=np.float32)
                _ = model(dummy, training=False)
                self.models[model_id] = model
                self._init_gradcam(model_id, model)
                print(f"[ml_service] Loaded {model_id} from {path}")
            except Exception as exc:
                print(f"[ml_service] Failed loading {model_id}: {exc}")

    def _init_gradcam(self, model_id: str, model: tf.keras.Model) -> None:
        target_name = GRADCAM_LAYER_PREFS.get(model_id)
        if not target_name:
            return
        try:
            conv_layer = model.get_layer(target_name)
            if isinstance(model, tf.keras.Sequential):
                # Functional wrapper over Sequential layers avoids Keras 3 input graph quirks
                inp = tf.keras.Input(shape=(28, 28, 1))
                x = inp
                conv_out = None
                for layer in model.layers:
                    x = layer(x)
                    if layer.name == target_name:
                        conv_out = x
                if conv_out is not None:
                    self.gradcam_models[model_id] = tf.keras.Model(inputs=inp, outputs=[conv_out, x])
            else:
                self.gradcam_models[model_id] = tf.keras.Model(
                    inputs=model.inputs,
                    outputs=[conv_layer.output, model.output],
                )
        except Exception as exc:
            print(f"[ml_service] Grad-CAM init skipped for {model_id}: {exc}")

    def reload_artifacts(self) -> None:
        """Reload metrics and models if retrained."""
        self.models.clear()
        self.gradcam_models.clear()
        self._load_all()

    def available_model_ids(self) -> list[str]:
        ids = list(self.models.keys())
        if len(ids) >= 2:
            ids = ["ensemble"] + ids
        return ids

    def _resolve_model_id(self, requested: str | None) -> str:
        available = self.available_model_ids()
        if not available:
            raise RuntimeError("No trained models found in models/. Run train_model.py first.")
        if requested and requested in available:
            return requested
        if "ensemble" in available:
            return "ensemble"
        if "advanced_cnn" in available:
            return "advanced_cnn"
        return available[0]

    def _predict_tensor(self, tensor: np.ndarray, model_id: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Run inference on a (1, 28, 28, 1) tensor. Returns (probs_10, per_model_votes)."""
        votes: list[dict[str, Any]] = []

        if model_id == "ensemble":
            weighted_sum = np.zeros(10, dtype=np.float32)
            total_w = 0.0
            for mid, model in self.models.items():
                w = self.weights.get(mid, 1.0)
                p = model(tensor, training=False).numpy()[0]
                weighted_sum += w * p
                total_w += w
                pred_d = int(np.argmax(p))
                votes.append({
                    "model_id": mid,
                    "display_name": self._display_name(mid),
                    "weight": round(w, 2),
                    "predicted_digit": pred_d,
                    "confidence": round(float(p[pred_d]) * 100.0, 2),
                    "probabilities": [round(float(v), 4) for v in p],
                })
            probs = weighted_sum / max(total_w, 1e-6)
            return probs, votes

        model = self.models[model_id]
        probs = model(tensor, training=False).numpy()[0]
        pred_d = int(np.argmax(probs))
        votes.append({
            "model_id": model_id,
            "display_name": self._display_name(model_id),
            "weight": 1.0,
            "predicted_digit": pred_d,
            "confidence": round(float(probs[pred_d]) * 100.0, 2),
            "probabilities": [round(float(v), 4) for v in probs],
        })
        return probs, votes

    def _display_name(self, model_id: str) -> str:
        meta = self.metrics_cache.get("models", {}).get(model_id)
        if meta and meta.get("display_name"):
            return str(meta["display_name"])
        return {
            "ensemble": "Soft-Voting Ensemble",
            "advanced_cnn": "Advanced CNN",
            "baseline_cnn": "Baseline CNN",
            "deep_mlp": "Deep MLP",
        }.get(model_id, model_id)

    def compute_gradcam_overlay(
        self,
        tensor: np.ndarray,
        canvas_28: np.ndarray,
        class_index: int,
        model_id: str,
        out_size: int = 196,
    ) -> dict[str, str] | None:
        """Compute Grad-CAM saliency map and blended overlay for a predicted class."""
        cam_source = model_id
        if model_id == "ensemble":
            cam_source = "advanced_cnn" if "advanced_cnn" in self.gradcam_models else (
                "baseline_cnn" if "baseline_cnn" in self.gradcam_models else ""
            )
        grad_model = self.gradcam_models.get(cam_source)
        if grad_model is None:
            return None

        try:
            inp_tf = tf.convert_to_tensor(tensor, dtype=tf.float32)
            with tf.GradientTape() as tape:
                conv_outputs, preds = grad_model(inp_tf, training=False)
                # preds could be a list in some Keras versions
                if isinstance(preds, (list, tuple)):
                    preds = preds[0]
                target_score = preds[:, class_index]

            grads = tape.gradient(target_score, conv_outputs)
            if grads is None:
                return None

            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_map = conv_outputs[0]
            heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
            heatmap = tf.maximum(heatmap, 0.0)
            max_h = tf.reduce_max(heatmap)
            if float(max_h) <= 1e-8:
                heatmap = tf.zeros_like(heatmap)
            else:
                heatmap = heatmap / max_h

            hm_np = heatmap.numpy()
            hm_img = Image.fromarray((hm_np * 255.0).astype(np.uint8), mode="L").resize(
                (out_size, out_size), Image.Resampling.BICUBIC
            )
            hm_norm = np.array(hm_img, dtype=np.float32) / 255.0
            hm_rgb = _apply_heatmap_colormap(hm_norm)

            digit_big = np.array(
                Image.fromarray(canvas_28, mode="L").resize((out_size, out_size), Image.Resampling.NEAREST),
                dtype=np.float32,
            )
            digit_rgb = np.stack([digit_big, digit_big, digit_big], axis=-1)

            # Blend heatmap over grayscale digit cleanly
            alpha = np.clip(hm_norm * 0.72 + 0.12, 0.12, 0.78)[:, :, None]
            overlay = np.clip(digit_rgb * (1.0 - alpha) + hm_rgb.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

            return {
                "source_model": self._display_name(cam_source),
                "heatmap": image_to_data_url(Image.fromarray(hm_rgb, mode="RGB")),
                "overlay": image_to_data_url(Image.fromarray(overlay, mode="RGB")),
            }
        except Exception as exc:
            print(f"[ml_service] Grad-CAM error: {exc}")
            return None

    def _format_prediction(
        self,
        probs: np.ndarray,
        votes: list[dict[str, Any]],
    ) -> dict[str, Any]:
        top_indices = np.argsort(-probs)
        pred_digit = int(top_indices[0])
        confidence = round(float(probs[pred_digit]) * 100.0, 2)
        entropy, uncertainty = _compute_entropy(probs)

        top3 = [
            {
                "digit": int(i),
                "probability": round(float(probs[i]) * 100.0, 2),
            }
            for i in top_indices[:3]
        ]

        # Agreement across models (for ensemble)
        agreement = None
        if len(votes) > 1:
            agree_count = sum(1 for v in votes if v["predicted_digit"] == pred_digit)
            agreement = {
                "agreed": agree_count,
                "total": len(votes),
                "unanimous": agree_count == len(votes),
            }

        return {
            "predicted_digit": pred_digit,
            "confidence": confidence,
            "is_low_confidence": confidence < 70.0,
            "entropy_bits": entropy,
            "uncertainty_pct": uncertainty,
            "probabilities": [round(float(v) * 100.0, 2) for v in probs],
            "top3": top3,
            "model_votes": votes,
            "agreement": agreement,
        }

    def predict_single(
        self,
        image_bytes: bytes,
        model_id: str | None = "ensemble",
        enhance_photo: bool = True,
        include_gradcam: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        resolved_model = self._resolve_model_id(model_id)
        image = load_image_from_bytes(image_bytes)
        processed = preprocess_single_digit(image, enhance_photo=enhance_photo, include_stages=True)
        if processed is None:
            return {"ok": False, "error": "No visible digit detected. Please draw or upload a clearer digit."}

        probs, votes = self._predict_tensor(processed.tensor, resolved_model)
        result = self._format_prediction(probs, votes)

        gradcam = None
        if include_gradcam:
            gradcam = self.compute_gradcam_overlay(
                processed.tensor,
                processed.canvas_28,
                result["predicted_digit"],
                resolved_model,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "mode": "single",
            "model_id": resolved_model,
            "model_name": self._display_name(resolved_model),
            "latency_ms": latency_ms,
            "was_inverted": processed.was_inverted,
            "stages": processed.stages,
            "gradcam": gradcam,
            "grid_28": processed.grid_28,
            "bbox": {
                "left": processed.bbox[0],
                "top": processed.bbox[1],
                "right": processed.bbox[2],
                "bottom": processed.bbox[3],
                "image_w": processed.image_size[0],
                "image_h": processed.image_size[1],
            },
            **result,
        }

    def predict_multi(
        self,
        image_bytes: bytes,
        model_id: str | None = "ensemble",
        enhance_photo: bool = True,
        include_gradcam: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        resolved_model = self._resolve_model_id(model_id)
        image = load_image_from_bytes(image_bytes)
        segmented = segment_digits(image, enhance_photo=enhance_photo, max_digits=20)
        if segmented is None or not segmented["digits"]:
            return {"ok": False, "error": "No digits detected. Try increasing contrast or spacing digits slightly."}

        w, h = segmented["image_size"]
        items: list[dict[str, Any]] = []
        number_str = []

        for idx, d in enumerate(segmented["digits"]):
            probs, votes = self._predict_tensor(d.tensor, resolved_model)
            pred = self._format_prediction(probs, votes)
            number_str.append(str(pred["predicted_digit"]))

            gradcam = None
            if include_gradcam and len(segmented["digits"]) <= 12:
                gradcam = self.compute_gradcam_overlay(
                    d.tensor, d.canvas_28, pred["predicted_digit"], resolved_model, out_size=140
                )

            left, top, right, bottom = d.bbox
            items.append({
                "index": idx,
                "bbox": {
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    "x_pct": round(left / w * 100.0, 2),
                    "y_pct": round(top / h * 100.0, 2),
                    "w_pct": round((right - left) / w * 100.0, 2),
                    "h_pct": round((bottom - top) / h * 100.0, 2),
                },
                "cropped": d.stages.get("cropped", ""),
                "final_28": d.stages.get("final_28", ""),
                "gradcam": gradcam,
                "grid_28": d.grid_28,
                **pred,
            })

        avg_conf = round(float(np.mean([it["confidence"] for it in items])), 2)
        min_conf = round(float(np.min([it["confidence"] for it in items])), 2)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "ok": True,
            "mode": "multi",
            "model_id": resolved_model,
            "model_name": self._display_name(resolved_model),
            "latency_ms": latency_ms,
            "was_inverted": segmented["was_inverted"],
            "predicted_number": "".join(number_str),
            "digit_count": len(items),
            "average_confidence": avg_conf,
            "min_confidence": min_conf,
            "image_size": {"width": w, "height": h},
            "grayscale_preview": segmented["grayscale_preview"],
            "cleaned_preview": segmented["cleaned_preview"],
            "digits": items,
        }

    def predict_batch(
        self,
        files: list[tuple[str, bytes]],
        model_id: str | None = "ensemble",
        enhance_photo: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        resolved_model = self._resolve_model_id(model_id)
        rows: list[dict[str, Any]] = []

        for filename, data in files[:40]:
            try:
                image = load_image_from_bytes(data)
                processed = preprocess_single_digit(image, enhance_photo=enhance_photo, include_stages=True)
                if processed is None:
                    rows.append({
                        "filename": filename,
                        "ok": False,
                        "error": "No visible digit detected",
                    })
                    continue
                probs, votes = self._predict_tensor(processed.tensor, resolved_model)
                pred = self._format_prediction(probs, votes)
                rows.append({
                    "filename": filename,
                    "ok": True,
                    "thumbnail": processed.stages.get("final_28", ""),
                    "predicted_digit": pred["predicted_digit"],
                    "confidence": pred["confidence"],
                    "entropy_bits": pred["entropy_bits"],
                    "is_low_confidence": pred["is_low_confidence"],
                    "top2": pred["top3"][:2],
                })
            except Exception as exc:
                rows.append({"filename": filename, "ok": False, "error": str(exc)})

        ok_rows = [r for r in rows if r["ok"]]
        avg_conf = round(float(np.mean([r["confidence"] for r in ok_rows])), 2) if ok_rows else 0.0
        low_conf_count = sum(1 for r in ok_rows if r["is_low_confidence"])

        return {
            "ok": True,
            "model_id": resolved_model,
            "model_name": self._display_name(resolved_model),
            "total_files": len(rows),
            "succeeded": len(ok_rows),
            "failed": len(rows) - len(ok_rows),
            "average_confidence": avg_conf,
            "low_confidence_count": low_conf_count,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "results": rows,
        }

    def get_models_summary(self) -> dict[str, Any]:
        available = self.available_model_ids()
        meta_models = self.metrics_cache.get("models", {})
        items = []
        for mid in available:
            m = meta_models.get(mid, {})
            items.append({
                "id": mid,
                "display_name": self._display_name(mid),
                "description": m.get("description", ""),
                "accuracy": m.get("accuracy"),
                "loss": m.get("loss"),
                "errors_count": m.get("errors_count"),
                "macro_f1": m.get("macro_f1"),
                "params": m.get("params"),
                "size_mb": m.get("size_mb"),
                "latency_ms": m.get("latency_ms"),
                "supports_gradcam": bool(m.get("supports_gradcam", mid in self.gradcam_models or mid == "ensemble")),
                "weights": m.get("weights") if mid == "ensemble" else None,
                "architecture": m.get("architecture", []),
            })
        return {
            "models": items,
            "default_model": self._resolve_model_id(None),
            "best_model": self.metrics_cache.get("best_model"),
        }

    def get_metrics(self) -> dict[str, Any]:
        return self.metrics_cache

    def get_error_samples(self) -> list[dict[str, Any]]:
        return self.error_samples_cache
