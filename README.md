# MNIST Studio — Advanced Handwritten Digit Recognition Platform

An end-to-end computer vision and deep learning web platform for handwritten digit recognition, upgraded with a **multi-model ensemble**, **multi-digit segmentation**, **Center-of-Mass MNIST preprocessing**, **Grad-CAM explainability**, **interactive benchmarking analytics**, and an **active-learning feedback loop**.

---

## Key Features

### Deep Learning & Computer Vision
- **4 Inference Modes**: Switch live between **Soft-Voting Ensemble (99.43%)**, **Advanced CNN (99.31%)**, **Baseline CNN (99.13%)**, and **Deep MLP (98.17%)**.
- **Advanced CNN Architecture**: Functional Keras 3 network with 3 convolutional blocks, `BatchNormalization`, `SpatialDropout2D`, `GlobalAveragePooling2D`, `ReduceLROnPlateau` scheduling, and geometric data augmentation (`RandomRotation`, `RandomTranslation`, `RandomZoom`) applied during training and stripped for fast inference.
- **Production-Grade Preprocessing (`src/preprocessing.py`)**:
  - Automatic light/dark polarity detection using robust median border estimation.
  - Adaptive illumination & shadow cleanup for real-world phone photos.
  - Otsu-guided foreground thresholding and aspect-ratio-preserving resize.
  - **Center-of-Mass (COM) alignment** onto a 28×28 canvas (matching original MNIST dataset creation).
- **Multi-Digit Segmentation**: Connected-component labeling with broken-stroke merging (e.g., detached bars on `5` and `7`) and reading-order sorting with interactive bounding boxes.
- **Explainable AI (Grad-CAM)**: Real gradient-weighted class activation heatmaps generated with `tf.GradientTape`, overlaid onto the input digit to show which pixels drove the decision.
- **Uncertainty Quantification**: Shannon entropy (bits) and normalized uncertainty score with automatic low-confidence warnings.

### Modern Web Application (`MNIST Studio`)
- **Draw Canvas**: Smooth Pointer Events HTML5 canvas (mouse/touch/stylus) with brush size slider, pen/eraser, undo/redo stack, keyboard shortcuts, and debounced **Auto-Predict** as you draw.
- **Single & Multi-Digit Modes**: Square canvas for single digits or wide canvas for sequences (e.g., `2026`).
- **Image Upload & Batch Processing**: Drag-and-drop single uploads or batch upload up to 40 images with CSV export.
- **Live Pipeline & 28×28 Tensor Inspector**: Inspect every step (`Grayscale → Cleaned → Crop → 28×28 COM → Grad-CAM`) plus a hoverable 28×28 normalized pixel grid.
- **Analytics Dashboard**: Interactive SVG model comparison chart, training/validation accuracy & loss curves, hoverable 10×10 confusion matrix, per-class Precision/Recall/F1 table, and an **Error Analysis Gallery** of the hardest misclassified test digits (click any card to test it live!).
- **Active Learning Feedback & History**: Browser session history (`localStorage`) + server-persisted feedback log (`data/feedback.jsonl`) with CSV exports.
- **Dark & Light Themes**: Full theme switcher saved in `localStorage`.

---

## Benchmark Results (MNIST 10,000 Test Set)

| Model | Test Accuracy | Errors / 10k | Loss | Macro F1 | Parameters | Model Size | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Deep MLP (`mlp_model.keras`) | 98.17% | 183 | 0.0604 | 0.9816 | 236,298 | 2.75 MB | 3.32 ms |
| Baseline CNN (`digit_model.keras`) | 99.13% | 87 | 0.0262 | 0.9912 | 121,930 | 1.43 MB | 4.49 ms |
| Advanced CNN (`advanced_cnn.keras`) | 99.31% | 69 | 0.0194 | 0.9930 | 131,818 | 1.61 MB | 11.99 ms |
| **Soft-Voting Ensemble (Best)** | **99.43%** | **57** | **0.0182** | **0.9942** | 490,046 total | 5.79 MB | 19.80 ms |

> **Error Reduction vs Baseline CNN:** **-34.5%** (from 87 errors down to 57 errors out of 10,000 test images).
>
> Ensemble weights: `Advanced CNN (55%)` + `Baseline CNN (30%)` + `Deep MLP (15%)`.

![Model Comparison](screenshots/model_comparison.png)
![Training History](screenshots/training_history.png)
![Ensemble Confusion Matrix](screenshots/confusion_matrix.png)

## Live UI Screenshots

![MNIST Studio Predict View](screenshots/ui_studio_predict.png)
![Multi-Digit Segmentation](screenshots/ui_studio_multi.png)
![Analytics Dashboard](screenshots/ui_analytics.png)

---

## Mandatory Submission Checklist

| # | Requirement | Location | Status |
| :---: | :--- | :--- | :---: |
| **1** | **Code Files (`.py` / `.ipynb`)** | `server.py`, `src/`, `scripts/`, `static/`, `notebooks/MNIST_Digit_Recognition_Walkthrough.ipynb` | Ready |
| 2 | **Dataset (`.csv`)** | `dataset/mnist_train.csv` (60k rows), `dataset/mnist_test.csv` (10k rows) | Ready |
| 3 | **Requirements File** | `requirements.txt` | Ready |
| 4 | **Project Report (`.pdf`)** | `docs/MNIST_Studio_Project_Report.pdf` (includes overview, benchmarks & UI screenshots) | Ready |

> **GitHub push note:** `dataset/mnist_train.csv` is ~104.6 MB, which exceeds GitHub's 100 MB single-file limit. Keep it locally for zip/portal submissions; for GitHub, use Git LFS or regenerate it anytime via `python scripts/prepare_dataset.py`.

---

## Project Structure

```text
Handwritten-Digit-Recognition-MNIST/
├── server.py               # Main Starlette + Uvicorn REST API & web server
├── run_web.bat             # One-click Windows launcher
├── requirements.txt        # Python dependencies
├── README.md               # Documentation, benchmarks & quick start
├── src/                    # Core ML & computer vision package
│   ├── __init__.py
│   ├── preprocessing.py    # Polarity fix, photo cleanup, COM alignment & segmentation
│   └── ml_service.py       # Model registry, soft-voting ensemble & Grad-CAM engine
├── static/                 # Modern HTML5/CSS/JS frontend + sample digits
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── samples/            # Curated MNIST sample images (0–9)
├── scripts/                # Training, dataset prep & report/screenshot utilities
│   ├── prepare_dataset.py  # MNIST CSV downloader & sample visualizer
│   ├── train_model.py      # Multi-model training, evaluation & chart exporter
│   ├── capture_screenshots.py
│   └── generate_project_report.py
├── models/                 # Trained .keras models, metrics.json & error_samples.json
├── dataset/                # Cached MNIST train/test CSV files
├── notebooks/              # MNIST_Digit_Recognition_Walkthrough.ipynb
├── docs/                   # Final submission report PDF
│   └── MNIST_Studio_Project_Report.pdf
├── screenshots/            # High-DPI benchmark charts & live UI screenshots
└── tests/                  # validate_artifacts.py & test_suite.py (12 automated tests)
```

---

## Verification & Automated Tests

```powershell
# Validate datasets, models, metrics JSON, samples, and source files
python tests/validate_artifacts.py

# Run unit & integration test suite (preprocessing, API, models, Grad-CAM, feedback)
python tests/test_suite.py
```

Verified results:
- `tests/validate_artifacts.py`: **`[PASS]`**
- `tests/test_suite.py`: **`12 / 12 tests passed`** (0 failures)

---

## Quick Start

> **Prerequisites:** Python **3.10+** installed on your system. A virtual environment is **recommended** (to avoid package conflicts), though not strictly required. Pretrained models are already included — you do **not** need to retrain to run the website.

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd Handwritten-Digit-Recognition-MNIST
```

### 2. Create & Activate a Virtual Environment *(recommended)*
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
**Windows (CMD):**
```bat
python -m venv .venv
.venv\Scripts\activate.bat
```
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Start the Web Application
```bash
python server.py
```
Then open **http://127.0.0.1:8000** in your browser.  
*(On Windows, you can also double-click `run_web.bat` — it automatically uses `.venv` if present, or falls back to system `python`.)*

> **Running without a virtual environment?** Just skip Step 2 and run `pip install -r requirements.txt` followed by `python server.py`.

### 5. Retrain & Re-benchmark All Models *(optional)*
Pretrained models and `models/metrics.json` are already included. If you want to regenerate the dataset CSVs or retrain from scratch:
```bash
python scripts/prepare_dataset.py   # Optional: downloads/exports MNIST CSVs
python scripts/train_model.py --advanced-epochs 10 --mlp-epochs 8
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Server status, TensorFlow version & loaded models |
| `GET` | `/api/models` | Available models, metrics & layer-by-layer architecture |
| `GET` | `/api/metrics` | Full test benchmarks, histories & confusion matrices |
| `GET` | `/api/errors` | Misclassified test samples for Error Analysis |
| `GET` | `/api/samples` | Curated MNIST sample images (0–9) |
| `POST` | `/api/predict` | Single or multi-digit inference (multipart file or base64 JSON) |
| `POST` | `/api/predict-batch` | Batch prediction for up to 40 uploaded images |
| `GET` | `/api/feedback` | Active-learning feedback entries & user-verified accuracy |
| `POST` | `/api/feedback` | Log a verified prediction or correction |
| `GET` | `/api/feedback/export` | Download feedback log as CSV |
| `DELETE` | `/api/feedback` | Clear server feedback log |

---

## Keyboard Shortcuts

- `Enter` — Run prediction
- `C` — Clear canvas
- `Ctrl + Z` / `Ctrl + Y` — Undo / Redo stroke
- `1` / `2` / `3` — Switch between Draw / Upload / Batch modes
- `Esc` — Close modal

---

## Tech Stack

- **Deep Learning**: TensorFlow / Keras 3 (Functional API, Grad-CAM via `GradientTape`)
- **Computer Vision**: NumPy, SciPy (`ndimage`), Pillow
- **Backend**: Starlette, Uvicorn, ASGI
- **Frontend**: HTML5 Canvas, Pointer Events, SVG Data Visualizations, CSS Design System
- **Evaluation**: scikit-learn, Matplotlib
