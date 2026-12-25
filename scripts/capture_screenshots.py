"""
Capture crisp, high-DPI live screenshots of MNIST Studio UI & regenerate
gridless confusion matrix charts for README and the PDF Project Report.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uvicorn
import websockets
from PIL import Image

import server

SCREENSHOTS_DIR = ROOT / "screenshots"
SCREENSHOTS_DIR.mkdir(exist_ok=True)


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    raise RuntimeError("No Chrome or Edge executable found.")


def regenerate_clean_confusion_matrices() -> None:
    metrics = json.loads((ROOT / "models/metrics.json").read_text(encoding="utf-8"))
    specs = [
        ("ensemble", f"MNIST Confusion Matrix — Soft-Voting Ensemble ({metrics['models']['ensemble']['accuracy']:.2f}%)", "confusion_matrix.png"),
        ("advanced_cnn", f"MNIST Confusion Matrix — Advanced CNN ({metrics['models']['advanced_cnn']['accuracy']:.2f}%)", "confusion_matrix_advanced.png"),
    ]
    for key, title, filename in specs:
        arr = np.array(metrics["models"][key]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(7.4, 6.2), dpi=160)
        ax.grid(False)
        im = ax.imshow(arr, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
        ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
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
        fig.savefig(SCREENSHOTS_DIR / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)
    print("[charts] Regenerated clean confusion matrices.")


def build_multi_digit_data_url(digits: list[int]) -> str:
    canvas = Image.new("L", (690, 300), 0)
    spacing = 152
    start_x = (690 - (len(digits) - 1) * spacing - 116) // 2
    for i, d in enumerate(digits):
        im = Image.open(ROOT / f"static/samples/sample_{d}.png").convert("L").resize((116, 116), Image.Resampling.NEAREST)
        canvas.paste(im, (start_x + i * spacing, 92))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def cdp_send(ws, msg_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"id": msg_id, "method": method}
    if params:
        payload["params"] = params
    await ws.send(json.dumps(payload))
    while True:
        raw = await ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            if "error" in data:
                raise RuntimeError(f"CDP error in {method}: {data['error']}")
            return data.get("result", {})


async def capture_all(url: str) -> None:
    browser_exe = find_browser()
    debug_port = 9337
    tmp_profile = tempfile.mkdtemp(prefix="mnist_cdp_")

    proc = subprocess.Popen(
        [
            browser_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={tmp_profile}",
            "--window-size=1440,960",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = None
        for _ in range(40):
            try:
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/list", timeout=1).read())
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.25)
        if not ws_url:
            raise RuntimeError("Could not attach to headless browser CDP endpoint.")

        msg_id = 1
        async with websockets.connect(ws_url, max_size=30 * 1024 * 1024) as ws:
            async def run(method: str, params: dict | None = None):
                nonlocal msg_id
                res = await cdp_send(ws, msg_id, method, params)
                msg_id += 1
                return res

            async def eval_js(expr: str):
                res = await run("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
                return res.get("result", {}).get("value")

            async def screenshot(filename: str, height: int = 960, full_page: bool = False):
                if full_page:
                    metrics = await run("Page.getLayoutMetrics")
                    content_h = min(2200, int(metrics.get("contentSize", {}).get("height", height)))
                    await run("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": content_h, "deviceScaleFactor": 1.5, "mobile": False})
                    await asyncio.sleep(0.35)
                else:
                    await run("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": height, "deviceScaleFactor": 1.5, "mobile": False})
                    await asyncio.sleep(0.25)
                shot = await run("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
                out_path = SCREENSHOTS_DIR / filename
                out_path.write_bytes(base64.b64decode(shot["data"]))
                print(f"[shot] Saved {out_path.name} ({out_path.stat().st_size // 1024} KB)")

            await run("Page.enable")
            await run("Runtime.enable")
            await run("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 960, "deviceScaleFactor": 1.5, "mobile": False})
            await run("Page.navigate", {"url": url})
            await asyncio.sleep(2.0)

            # Wait until API bootstrap finishes
            for _ in range(30):
                ready = await eval_js("document.querySelector('#apiStatusDot')?.classList.contains('online') && document.querySelectorAll('.sample-tile').length === 10")
                if ready:
                    break
                await asyncio.sleep(0.3)

            # 1. Studio — Single Digit Prediction (Sample 7) with Grad-CAM & Pipeline
            await eval_js("document.querySelector(\".sample-tile[data-sample-url*='sample_7']\")?.click();")
            for _ in range(30):
                done = await eval_js("!document.querySelector('#singleResultView').classList.contains('hidden') && !document.querySelector('#pipelineCard').classList.contains('hidden')")
                if done:
                    break
                await asyncio.sleep(0.25)
            await asyncio.sleep(0.6)
            await screenshot("ui_studio_predict.png", full_page=True)

            # 2. Studio — Light Theme preview
            await eval_js("document.querySelector('#themeToggle').click();")
            await asyncio.sleep(0.4)
            await screenshot("ui_studio_light.png", height=960, full_page=False)
            await eval_js("document.querySelector('#themeToggle').click();")
            await asyncio.sleep(0.25)

            # 3. Studio — Multi-Digit Sequence '2026'
            multi_url = build_multi_digit_data_url([2, 0, 2, 6])
            js_multi = f"""
            (() => {{
              document.querySelector("[data-detect-mode='multi']").click();
              const img = new Image();
              return new Promise((resolve) => {{
                img.onload = () => {{
                  const c = document.getElementById('drawCanvas');
                  const g = c.getContext('2d');
                  g.fillStyle = '#000';
                  g.fillRect(0, 0, c.width, c.height);
                  g.drawImage(img, 0, 0, c.width, c.height);
                  document.getElementById('canvasHint').classList.add('hidden-hint');
                  document.getElementById('predictBtn').click();
                  resolve(true);
                }};
                img.src = '{multi_url}';
              }});
            }})()
            """
            await eval_js(js_multi)
            for _ in range(40):
                done = await eval_js("!document.querySelector('#multiResultView').classList.contains('hidden')")
                if done:
                    break
                await asyncio.sleep(0.25)
            await asyncio.sleep(0.7)
            await screenshot("ui_studio_multi.png", full_page=True)

            # 4. Analytics & Benchmarks Dashboard
            await eval_js("document.querySelector(\".nav-tab[data-tab='analytics']\").click();")
            await asyncio.sleep(0.8)
            await screenshot("ui_analytics.png", full_page=True)

            # 5. Architecture & API Reference
            await eval_js("document.querySelector(\".nav-tab[data-tab='architecture']\").click();")
            await asyncio.sleep(0.7)
            await screenshot("ui_architecture.png", full_page=True)

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except Exception:
            proc.kill()


def main() -> None:
    regenerate_clean_confusion_matrices()
    port = 8771
    config = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
            break
        except Exception:
            time.sleep(0.25)

    try:
        asyncio.run(capture_all(f"http://127.0.0.1:{port}/"))
    finally:
        srv.should_exit = True
        thread.join(timeout=3)


if __name__ == "__main__":
    main()
