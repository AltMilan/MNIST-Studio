"""Automated unit & integration test suite for MNIST Studio."""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import unittest
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import uvicorn
from PIL import Image

import server
from src.preprocessing import preprocess_single_digit, segment_digits


class TestPreprocessing(unittest.TestCase):
    """Verify image polarity detection, COM centering, and multi-digit segmentation."""

    def test_single_digit_dark_canvas(self):
        img = Image.open("static/samples/sample_3.png").convert("L")
        res = preprocess_single_digit(img)
        self.assertIsNotNone(res)
        self.assertEqual(res.tensor.shape, (1, 28, 28, 1))
        self.assertEqual(res.tensor.dtype, np.float32)
        self.assertFalse(res.was_inverted)
        self.assertGreaterEqual(float(res.tensor.min()), 0.0)
        self.assertLessEqual(float(res.tensor.max()), 1.0)
        self.assertEqual(len(res.grid_28), 28)
        self.assertEqual(len(res.grid_28[0]), 28)

    def test_single_digit_light_paper_auto_invert(self):
        img = Image.open("static/samples/sample_8.png").convert("L")
        inverted = Image.eval(img, lambda p: 255 - p)
        res = preprocess_single_digit(inverted)
        self.assertIsNotNone(res)
        self.assertTrue(res.was_inverted)
        self.assertIn("final_28", res.stages)

    def test_blank_canvas_returns_none(self):
        blank = Image.new("L", (200, 200), 0)
        self.assertIsNone(preprocess_single_digit(blank))
        self.assertIsNone(segment_digits(blank))

    def test_rgba_transparent_white_ink(self):
        rgba = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
        sample = Image.open("static/samples/sample_5.png").convert("L").resize((70, 70))
        arr = np.array(sample)
        patch = np.zeros((70, 70, 4), dtype=np.uint8)
        patch[:, :, 0:3] = 255
        patch[:, :, 3] = arr
        rgba.paste(Image.fromarray(patch, mode="RGBA"), (25, 25))
        res = preprocess_single_digit(rgba)
        self.assertIsNotNone(res)
        self.assertEqual(res.tensor.shape, (1, 28, 28, 1))

    def test_multi_digit_segmentation_order(self):
        canvas = Image.new("L", (640, 220), 0)
        for i, d in enumerate([4, 2, 9]):
            im = Image.open(f"static/samples/sample_{d}.png").convert("L").resize((110, 110))
            canvas.paste(im, (40 + i * 185, 55))
        seg = segment_digits(canvas)
        self.assertIsNotNone(seg)
        self.assertEqual(len(seg["digits"]), 3)
        xs = [d.bbox[0] for d in seg["digits"]]
        self.assertEqual(xs, sorted(xs))


class TestServerAndModels(unittest.TestCase):
    """Verify REST API endpoints, all neural models, Grad-CAM, and feedback loop."""

    PORT = 8769
    BASE = f"http://127.0.0.1:{PORT}"
    srv = None
    thread = None

    @classmethod
    def setUpClass(cls):
        config = uvicorn.Config(server.app, host="127.0.0.1", port=cls.PORT, log_level="error")
        cls.srv = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.srv.run, daemon=True)
        cls.thread.start()
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{cls.BASE}/api/health", timeout=1)
                return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("API server failed to start during tests.")

    @classmethod
    def tearDownClass(cls):
        if cls.srv is not None:
            cls.srv.should_exit = True
        if cls.thread is not None:
            cls.thread.join(timeout=3)

    def _get_json(self, path: str):
        with urllib.request.urlopen(f"{self.BASE}{path}") as r:
            self.assertEqual(r.status, 200)
            return json.loads(r.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict):
        req = urllib.request.Request(
            f"{self.BASE}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 200)
            return json.loads(r.read().decode("utf-8"))

    def _sample_data_url(self, digit: int) -> str:
        raw = Path(f"static/samples/sample_{digit}.png").read_bytes()
        return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    def test_health_and_metadata_endpoints(self):
        health = self._get_json("/api/health")
        self.assertEqual(health["status"], "ok")
        self.assertIn("ensemble", health["loaded_models"])
        self.assertIn("advanced_cnn", health["gradcam_ready"])

        models = self._get_json("/api/models")
        self.assertGreaterEqual(len(models["models"]), 4)

        metrics = self._get_json("/api/metrics")
        self.assertIn("ensemble", metrics["models"])
        self.assertGreater(metrics["models"]["ensemble"]["accuracy"], 99.0)

        errors = self._get_json("/api/errors")
        self.assertGreater(len(errors["samples"]), 0)

    def test_static_frontend_assets(self):
        html = urllib.request.urlopen(f"{self.BASE}/").read().decode("utf-8")
        css = urllib.request.urlopen(f"{self.BASE}/static/styles.css").read().decode("utf-8")
        js = urllib.request.urlopen(f"{self.BASE}/static/app.js").read().decode("utf-8")
        self.assertIn("MNIST Studio", html)
        self.assertIn("--accent", css)
        self.assertIn("/api/predict", js)

    def test_ensemble_accuracy_on_all_ten_samples(self):
        for d in range(10):
            res = self._post_json(
                "/api/predict",
                {"image": self._sample_data_url(d), "model_id": "ensemble", "mode": "single", "gradcam": True},
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["predicted_digit"], d)
            self.assertIsNotNone(res["gradcam"])
            self.assertEqual(len(res["probabilities"]), 10)
            self.assertEqual(len(res["model_votes"]), 3)

    def test_individual_models_and_gradcam(self):
        url = self._sample_data_url(7)
        for mid, expect_cam in [("advanced_cnn", True), ("baseline_cnn", True), ("deep_mlp", False)]:
            res = self._post_json("/api/predict", {"image": url, "model_id": mid, "mode": "single", "gradcam": True})
            self.assertTrue(res["ok"])
            self.assertEqual(res["predicted_digit"], 7)
            self.assertEqual(res["gradcam"] is not None, expect_cam)

    def test_multi_digit_light_paper_2026(self):
        canvas = Image.new("L", (640, 220), 245)
        for i, d in enumerate([2, 0, 2, 6]):
            im = Image.open(f"static/samples/sample_{d}.png").convert("L").resize((110, 110), Image.Resampling.NEAREST)
            canvas.paste(Image.eval(im, lambda p: 255 - p), (45 + i * 145, 55))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        res = self._post_json("/api/predict", {"image": b64, "model_id": "ensemble", "mode": "multi", "gradcam": True})
        self.assertTrue(res["ok"])
        self.assertTrue(res["was_inverted"])
        self.assertEqual(res["predicted_number"], "2026")
        self.assertEqual(res["digit_count"], 4)

    def test_batch_service(self):
        files = [(f"sample_{d}.png", Path(f"static/samples/sample_{d}.png").read_bytes()) for d in range(5)]
        res = server.get_service().predict_batch(files, model_id="ensemble")
        self.assertTrue(res["ok"])
        self.assertEqual(res["succeeded"], 5)
        self.assertEqual([r["predicted_digit"] for r in res["results"]], [0, 1, 2, 3, 4])

    def test_feedback_roundtrip_and_csv_export(self):
        fb = self._post_json(
            "/api/feedback",
            {"predicted_digit": 7, "true_digit": 7, "model_id": "ensemble", "confidence": 99.9, "mode": "single"},
        )
        self.assertTrue(fb["ok"])
        listing = self._get_json("/api/feedback")
        self.assertGreaterEqual(listing["total"], 1)
        csv_data = urllib.request.urlopen(f"{self.BASE}/api/feedback/export").read().decode("utf-8")
        self.assertIn("predicted_digit,true_digit", csv_data)
        urllib.request.urlopen(urllib.request.Request(f"{self.BASE}/api/feedback", method="DELETE"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
