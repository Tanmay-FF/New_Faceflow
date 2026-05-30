# FaceFlow Pipeline

A high-performance, modular face-processing pipeline for **detection → alignment → classification → recognition**, built entirely on [ONNX Runtime](https://onnxruntime.ai/) and OpenCV. It is CPU-optimized for edge/server deployment and processes whole directory trees of images in a single run, emitting per-image / per-face / summary CSV reports and an optional HTML gallery.

The entire pipeline is implemented in a single script: [faceflow.py](faceflow.py).

---

## ✨ Features

- **Two-stage detection** — a lightweight *buffer detector* (MobileNet) proposes face candidates, and a refined *RFB detector* confirms them, but only for faces that survive classification.
- **Classifier-gated recognition** — classification runs **before** the expensive RFB detection and recognition stages, so non-faces are discarded early and never reach the embedding models.
- **Dual alignment paths** — a *production crop* (from the full image) feeds the classifier, while a separate *recognition alignment* (from the padded buffer crop, with a scale/shift similarity transform) feeds the embedding model.
- **Mask-aware recognition** — automatically routes masked faces to a dedicated mask-recognition model and clear faces to the standard model.
- **Aggressive CPU thread control** — single-threaded OpenCV/OMP/MKL with ONNX Runtime graph optimization for predictable, high-throughput inference.
- **Recursive batch processing** — walks nested directories, mirrors the input structure in the output folder.
- **Rich reporting** — per-image metrics, per-face classifier output, an aggregate benchmark summary (all as CSV), plus an optional HTML report grouping faces by outcome.

---

## 🏗️ Pipeline Architecture

```mermaid
graph TD
    A[Input Image] --> B[Stage 1: Buffer Detection<br/>MobileNet]
    B --> C{Faces found?}
    C -- No --> Z[Skip image]
    C -- Yes --> D[Stage 2: Production Cropping<br/>98-pt landmarks on full image]
    D --> E[Stage 3: Face / Mask Classification]
    E --> F{Is it a Face?}
    F -- Non-Face --> X[Discard<br/>outcome = Non-Face]
    F -- Face --> G[Stage 4: RFB Refined Detection<br/>on padded buffer crop]
    G --> H{RFB confirmed?}
    H -- No --> Y[No embedding<br/>outcome = NoRFB]
    H -- Yes --> I[Stage 5: Recognition Alignment<br/>similarity transform]
    I --> J{Masked?}
    J -- Mask --> K[Mask-Face Recognition Model]
    J -- Non-Mask --> L[Clear-Face Recognition Model]
    K --> M[Stage 6: Save L2-normalized Embedding]
    L --> M
```

### Detailed stage-by-stage flow

```text
Original Full Image
        │
        ▼
┌─────────────────────────┐
│  STAGE 1: Buffer Detect │  model_face_v2.onnx (MobileNet)
│  Runs once per image.   │
│  For each candidate:    │
│    ├── padded_crop  ────────────────►  (kept for Stage 4 RFB)
│    └── raw_bbox     ────────────────►  (unpadded, full-image coords)
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  STAGE 2: Production     │  landmark_model.onnx (98-pt)
│  Cropping               │  raw_bbox crop → 64x64 → landmarks
│  warpAffine on FULL img │  → getAffineTransform (PROD_DST_PTS)
│  → aligned_classifier   │  → 112x112 thumbnail
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  STAGE 3: Classification │  v2_light_weight_detector_after_encode.onnx
│  Two heads fire at once: │    face head : Face-Only / Non-Face
│    ├── face_probs        │    mask head : Mask / Non-Mask
│    └── mask_probs        │
└─────────────────────────┘
        │
        ├── face_prediction == "Non-Face"  ──►  ✗ skip RFB + embedding   (outcome = Non-Face)
        │
        │ face_prediction == "Face-Only"
        ▼
┌─────────────────────────┐
│  STAGE 4: RFB Detection  │  RFB_finetuned_with_postprocessing.onnx
│  on padded_crop          │  (the buffer crop, NOT the full image)
└─────────────────────────┘
        │
        ├── RFB returns None  ──►  ✗ no embedding   (outcome = MaskNet-NoRFB / ClearFR-NoRFB)
        │
        │ RFB returns bbox + face_crop
        ▼
┌─────────────────────────┐
│  STAGE 5: Recognition    │  landmark_model.onnx (98-pt, 2nd call)
│  Alignment               │  → estimate_norm (DST_PTS, SCALE_RATIO + SHIFT_Y)
│  warpAffine on padded    │  → warpAffine on padded_crop
│  → aligned_recognition   │  → 112x112
└─────────────────────────┘
        │
        ▼
┌─────────────────────────┐
│  STAGE 6: Embedding      │
│  (uses aligned_recognition, NOT aligned_classifier)
│    ├── Mask     ──►  maskedFace_recognition.onnx
│    └── Non-Mask ──►  clearFace_recognition.onnx
│  → L2-normalized vector saved to embedding_output/
└─────────────────────────┘
```

> **Why two aligned images?**
> - `aligned_classifier` — derived from the **full image** via the production crop; used **only** for classification.
> - `aligned_recognition` — derived from the **padded buffer crop** via RFB + a scale/shift similarity transform; used **only** for embedding generation.

---

## 📂 Directory Structure

```text
new_faceflow_git/
├── faceflow.py              # Main pipeline (detection → recognition + reporting)
├── create_virtual_env.py    # Helper that builds a venv and installs requirements
├── requirements.txt         # Python dependencies
├── .gitignore
├── README.md
└── onnx_models/             # Pre-trained ONNX models (see below)
    ├── model_face_v2.onnx                          # Stage 1: buffer detector
    ├── RFB_finetuned_with_postprocessing.onnx      # Stage 4: RFB refined detector
    ├── landmark_model.onnx                          # Stages 2 & 5: 98-pt landmarks
    ├── v2_light_weight_detector_after_encode.onnx   # Stage 3: face/mask classifier
    ├── clearFace_recognition.onnx                   # Stage 6: clear-face embeddings
    ├── maskedFace_recognition.onnx                  # Stage 6: masked-face embeddings
    └── voc-model-labels.txt
```

### Output layout (generated per run)

When pointed at an `--output_folder`, the pipeline produces:

```text
<output_folder>/
├── per_image_metrics.csv               # One row per image (timings + counts)
├── per_face_results.csv                # One row per face (classifier output + outcome)
├── summary_metrics.csv                 # Aggregate benchmark report (metric/value pairs)
├── report.html                         # Only with --html_report
├── _report_thumbs/                     # Only with --html_report (face thumbnails)
└── <mirrored input subdirs>/           # Only with --save_intermediate:
    ├── buffer_detection_output/        #   Stage 1 padded crops
    ├── production_cropped_for_classifier/  # Stage 2 aligned-classifier thumbnails
    ├── RFB_face_detection_output/      #   Stage 4 RFB crops
    ├── crop_and_aligned_output/        #   Stage 5 recognition-aligned crops
    └── embedding_output/               #   Stage 6 *_emb.txt embedding vectors
```

---

## 🧠 Models Used

All models live in [onnx_models/](onnx_models/):

| Stage | Model | Role |
|-------|-------|------|
| 1 — Buffer detection | `model_face_v2.onnx` | Fast MobileNet face-candidate proposal |
| 2 & 5 — Landmarks | `landmark_model.onnx` | 98-point facial landmark regression |
| 3 — Classification | `v2_light_weight_detector_after_encode.onnx` | Face/Non-Face + Mask/Non-Mask heads |
| 4 — RFB detection | `RFB_finetuned_with_postprocessing.onnx` | Refined detection with built-in NMS post-processing |
| 6 — Recognition (clear) | `clearFace_recognition.onnx` | Embeddings for unmasked faces |
| 6 — Recognition (mask) | `maskedFace_recognition.onnx` | Embeddings for masked faces |

---

## 🛠️ Environment Setup

**Requirements:** Python 3.10+ on Windows, Linux, or macOS.

### Option A — Automated (recommended)

[create_virtual_env.py](create_virtual_env.py) creates a virtual environment named `venv_<current-folder-name>` and installs everything from `requirements.txt`. It also unzips any `.zip` archives in the folder and removes empty directories.

```powershell
python create_virtual_env.py
```

This produces a venv such as `venv_new_faceflow_git/`. Activate it:

```powershell
# Windows (PowerShell)
.\venv_new_faceflow_git\Scripts\Activate.ps1

# Linux / macOS
source venv_new_faceflow_git/bin/activate
```

### Option B — Manual

```powershell
# Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows
# source venv/bin/activate          # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

**Dependencies** (`requirements.txt`):

```text
numpy
onnxruntime
onnxruntime_extensions
opencv_python
opencv_python_headless
scikit-image
```

> **Note:** The pipeline imports `onnxruntime_extensions` to register custom ops, `skimage.transform` for the similarity transform, and OpenCV (`cv2`). Install `scikit-image` (the `skimage==0.0` placeholder in `requirements.txt` is a stub — use `pip install scikit-image` if installation fails). Only one of `onnxruntime` / `onnxruntime_gpu` is needed; the script runs on `CPUExecutionProvider`.

---

## 🚀 Running the Pipeline

The script processes every `.jpg`, `.jpeg`, and `.png` found **recursively** under `--image_folder`.

### Minimal run (uses default model paths)

```powershell
python faceflow.py --image_folder .\test_img --output_folder .\output
```

### Full run with intermediate crops and HTML report

```powershell
python faceflow.py `
    --image_folder .\test_img `
    --output_folder .\output `
    --buffer_detector .\onnx_models\model_face_v2.onnx `
    --face_detector .\onnx_models\RFB_finetuned_with_postprocessing.onnx `
    --landmark .\onnx_models\landmark_model.onnx `
    --classifier .\onnx_models\v2_light_weight_detector_after_encode.onnx `
    --clearface_recognition .\onnx_models\clearFace_recognition.onnx `
    --maskface_recognition .\onnx_models\maskedFace_recognition.onnx `
    --save_intermediate `
    --html_report
```

On Linux/macOS, replace the backtick (`` ` ``) line continuations with backslashes (`\`) and use forward slashes in paths.

### What happens on startup

1. All six ONNX models load into CPU memory.
2. The pipeline **warms up** by processing a synthetic 1920×1080 blank image 5 times (stabilizes timing measurements).
3. Images are gathered recursively and processed one by one, printing a live per-image timing table.
4. A final benchmark summary and the CSV/HTML reports are written to `--output_folder`.

---

## ⚙️ Command-Line Arguments

| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `--image_folder` | str | **Yes** | — | Root folder to scan **recursively** for `.jpg` / `.jpeg` / `.png` images. |
| `--output_folder` | str | No | `output` | Destination for CSV reports, the HTML report, and (if enabled) intermediate crops. Input subdirectory structure is mirrored here. |
| `--buffer_detector` | str | No | `onnx_models/model_face_v2.onnx` | Stage 1 MobileNet buffer-detection model. |
| `--face_detector` | str | No | `onnx_models/RFB_finetuned_with_postprocessing.onnx` | Stage 4 RFB refined-detection model. |
| `--landmark` | str | No | `onnx_models/landmark_model.onnx` | 98-point landmark model used in Stages 2 and 5. |
| `--classifier` | str | No | `onnx_models/v2_light_weight_detector_after_encode.onnx` | Stage 3 face/mask classifier. |
| `--clearface_recognition` | str | No | `onnx_models/clearFace_recognition.onnx` | Stage 6 recognition model for unmasked faces. |
| `--maskface_recognition` | str | No | `onnx_models/maskedFace_recognition.onnx` | Stage 6 recognition model for masked faces. |
| `--save_intermediate` | flag | No | `False` | When set, saves every stage's intermediate crops/thumbnails to disk (see *Output layout*). |
| `--html_report` | flag | No | `False` | When set, writes `report.html` grouping every detected face by outcome (ClearFR / MaskNet / Non-Face) with thumbnails. |

### Tunable constants (edit in `faceflow.py`)

These are not CLI arguments but control pipeline behavior:

- `iou_thresh` (default `0.5`) and `score_thresh` (default `0.3`) — detection thresholds passed to the RFB detector.
- `face_threshold` (`0.49`) and `mask_threshold` (`0.33`) — classification decision thresholds in `face_classification()`.
- `PADDING_RATIO_H` / `PADDING_RATIO_W`, `SCALE_RATIO`, `SHIFT_Y` — crop padding and alignment-transform parameters.

---

## 📊 Reports & Benchmarks

At the end of a run the pipeline prints a benchmark summary to the terminal and writes three CSVs:

- **`per_image_metrics.csv`** — per-image face counts and stage timings (buffer / RFB / landmark / classifier / recognition / overhead / total, in ms) plus per-model invocation counts.
- **`per_face_results.csv`** — per-face classifier predictions, probabilities, outcome label, and whether an embedding was generated.
- **`summary_metrics.csv`** — aggregate metrics: detection funnel, classification breakdown, average per-call inference times, average per-image time, and **effective FPS**.

With `--html_report`, an additional `report.html` presents a thumbnail gallery grouped by outcome.

### Reading the terminal log legend

| Column | Meaning |
|--------|---------|
| `Buf -> RFB` | Buffer detections → RFB-confirmed faces |
| `NF / Mask / Clr` | Non-Face / Masked / Clear classification counts |
| `BufT` | Buffer detection time (per image) |
| `DetT` | RFB detection time (summed per recognized face) |
| `LM` | Landmark time (production crop + recognition alignment) |
| `Cls` | Classification time |
| `Rec` | Recognition/embedding time |
| `Over` | Overhead (CV2 ops, I/O, Python — not model inference) |
| `Total` | Total pipeline time per image |
```