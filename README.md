# Project 7: Handwritten Digit, Character & Automated Form Recognition System

An end-to-end computer vision and deep learning system that cleans scanned handwritten documents, segments digits, characters, and text lines, and performs automated structured form processing and clean note transcription.

---

## Student Details

| Field | Details |
| :--- | :--- |
| **Name of the Candidate** | SHOMBHUNATH KARAN |
| **Student Code** | `BWU/BCA/23/734` |
| **Registration Number** | `23013001548 of 2023-2024` |
| **Roll Number** | `23010346688` |
| **Programme** | Bachelor of Computer Applications (Honours) |
| **Semester** | `7th` |

---

## Project Objective

Design and implement an automated handwritten document processing pipeline that:
1. **Preprocesses** scanned or photographed handwritten pages through background cropping, shadow/illumination removal, denoising, binarization, skew correction, and bleed-through suppression.
2. **Routes & Aligns** structured forms automatically via 4-corner fiducial perspective warping or bordered cover-sheet verification, while falling back cleanly to line-by-line notes mode on unstructured pages.
3. **Segments & Classifies** individual digits, block characters, and cursive words using a **3-tier hybrid recognition pipeline** built with PyTorch CNNs and IAM-domain Transformer OCR.
4. **Exports** structured **JSON / CSV / TXT** data alongside **CamScanner-grade Clean PNG** scans through a browser UI, REST API, and standalone Google Colab notebook.

---

## Datasets & Verified Performance

| Dataset | Scope in System | Model Tier | Verified Evaluation |
| :--- | :--- | :--- | :--- |
| **MNIST Handwritten Digit Dataset** | Isolated numeric digits (`0–9`, e.g., Roll Number grids) | Custom PyTorch `DigitCNN` | **99.74% Test Accuracy** (`99.74%` Macro F1 on `10,000` samples) |
| **EMNIST Balanced Dataset** | Alphanumeric & distinct lowercase glyphs (`47` classes) | Custom PyTorch `CharCNN` | **90.23% Test Accuracy** (`90.11%` Macro F1 across `18,800` samples) |
| **IAM Handwriting Dataset** | Cursive words, punctuation `( ) / -`, and multi-line notes | Pretrained `microsoft/trocr-small-handwritten` | Integrated via `CursiveLineOCR` with word-chunked CPU/GPU decoding |

---

## System Architecture

```mermaid
flowchart LR
    A["1. Raw Scan / Photo"] --> B["2. CamScanner Crop & Cleanup (OpenCV)"]
    B --> C{"3. Document Router"}
    C -- "4-Fiducial Form" --> D1["Fiducial Perspective Warp"]
    C -- "Brainware Cover Sheet" --> D2["Border Warp + Blue Ink Mask"]
    C -- "Handwritten Notes" --> D3["Ruled-Line Removal + Line Split"]
    D1 --> E["4. 3-Tier OCR (MNIST / EMNIST / TrOCR)"]
    D2 --> E
    D3 --> E
    E --> F["5. Post-Processing & Exports (JSON / CSV / Clean PNG)"]
```

### Key Capabilities
- **Image Preprocessing (`src/preprocessing.py`):**
  - Morphological lighting division (`remove_uneven_illumination`)
  - Configurable denoising (`bilateral`, `median`, `nlm`, `gaussian`)
  - Thresholding (`adaptive`, `sauvola`, `otsu`) + connected-component speck removal
  - Auto background & watermark cropping (`extract_paper_page`), dual-threshold bleed-through hysteresis (`clean_notes_ink`), blue-pen extraction (`extract_colored_ink`), and projection-profile deskewing
- **Alignment & Segmentation (`src/segmentation.py`, `src/template_router.py`):**
  - 4-fiducial and border homography (`cv2.getPerspectiveTransform`) + structural layout verification (`verify_brainware_signature`)
  - Projection-valley line splitting across overlapping `g`/`y`/`p` descenders (`segment_lines`)
  - Vertical mark merging (`i`/`j` dots), touching-glyph valley splitting, and `20×20` aspect-preserving centering inside `28×28`
- **Hybrid 3-Tier Inference & Cleanup (`src/inference.py`, `src/sequence_ocr.py`, `src/postprocess.py`):**
  - Field-type `-inf` logit masking (`digits` vs `alpha` vs `alphanumeric`)
  - Wide-line word chunking (`560px`) for crisp `TrOCR` decoding + date (`DD/MM/YYYY`) and course-code formatters
- **Web UI, API & Colab (`server.py`, `web/`, `app.py`, `notebooks/`):**
  - Starlette REST backend (`/api/scan`, `/api/scan-batch`, `/api/scan-synthetic`, `/api/health`, `/api/reports`)
  - Apple/Google Scan glass frontend with webcam capture, bulk upload, 5-stage image inspection, **Clean PNG** view/download, and editable JSON/CSV/TXT exports

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python `3.12` |
| **Deep Learning & OCR** | PyTorch (`torch`, `torchvision`), Hugging Face `transformers` (`microsoft/trocr-small-handwritten`), `sentencepiece`, `huggingface_hub` |
| **Computer Vision** | OpenCV (`opencv-python`), NumPy, SciPy (`ndimage`), Pillow |
| **Evaluation & Plots** | `scikit-learn`, `matplotlib`, `seaborn`, `pandas` |
| **Backend & UI** | Starlette, Uvicorn, `python-multipart`, HTML5/CSS3/Vanilla JS, Streamlit (`app.py`) |
| **Testing** | `pytest` (`25` unit & live API integration tests) |

---

## Repository Structure

```text
Project 7/
├── data/
│   ├── form_templates/
│   │   ├── brainware_exam_cover.json
│   │   └── student_form.json
│   └── sample_forms/               # Printable blank form, sample scans & ground truths
├── models/
│   ├── digit_cnn.pt                # Trained MNIST DigitCNN weights
│   ├── char_cnn.pt                 # Trained EMNIST Balanced CharCNN weights
│   └── class_mappings.json
├── notebooks/
│   ├── Project7_Colab_AllInOne.ipynb  # Standalone 1-file Google Colab notebook
│   └── train_colab.ipynb              # Colab GPU training notebook
├── reports/
│   ├── figures/                    # Confusion matrices, training curves & error grids
│   └── metrics/                    # Evaluation metrics JSON files
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── template_router.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── sequence_ocr.py
│   ├── postprocess.py
│   ├── form_generator.py
│   └── form_processor.py
├── tests/                          # Automated unit & API test suite (25 tests)
├── web/                            # Starlette web frontend (HTML / CSS / JS)
├── app.py                          # Optional Streamlit dashboard
├── server.py                       # Starlette API + frontend server
├── start.ps1                       # Clean PowerShell port-8000 launcher
├── requirements.txt
└── pytest.ini
```

---

## How to Run

### Option 1 — Run Locally (Web App + API)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the Web UI at http://127.0.0.1:8000
.\start.ps1
```

Alternative launch or test commands:
```powershell
# Run automated tests
.\.venv\Scripts\pytest.exe -v

# Alternative Streamlit dashboard
.\.venv\Scripts\streamlit.exe run app.py
```

### Option 2 — Run in Google Colab (1-File Notebook)

1. Open [notebooks/Project7_Colab_AllInOne.ipynb](notebooks/Project7_Colab_AllInOne.ipynb) in Google Colab (**Runtime → T4 GPU**).
2. Run Cells `1–3` to set up dependencies and pipeline modules.
3. In Cell `4`, leave `MODE = "train"` to train on Colab GPU, or set `MODE = "upload"` to upload `models/digit_cnn.pt` and `models/char_cnn.pt` directly.
4. Run Cells `5–9` to run the built-in synthetic demo or upload real forms/notebook photos and export **JSON / CSV / TXT / Clean Scan PNG**.

---

<details>
<summary><strong>Exam & Viva Quick Revision (Key Numbers & Concepts)</strong></summary>

| Topic | Key Answer Summary |
| :--- | :--- |
| **Why `DigitCNN` + `CharCNN` + `TrOCR`?** | `DigitCNN` (`10` classes) prevents `0/O` & `1/I` errors on numbers (`99.74%`), `CharCNN` handles segmented single block letters (`90.23%`), and `TrOCR` handles connected cursive lines & punctuation (`( ) / -`). |
| **Why EMNIST Balanced (`47` classes)?** | Merges `15` visually identical upper/lower pairs (`c, i, j, k, l, m, o, p, s, u, v, w, x, y, z`) to avoid label noise, keeping `0–9`, `A–Z`, and `11` distinct lowercase classes (`a, b, d, e, f, g, h, n, q, r, t`). |
| **EMNIST Orientation Fix** | Raw `torchvision` EMNIST images are rotated/flipped; `fix_emnist_orientation()` transposes them upright via `Image.TRANSPOSE`. |
| **28×28 Glyph Normalization** | Scales the longest glyph edge to `20px` preserving aspect ratio and centers pixel mass at `(14, 14)` inside `28×28` to match MNIST/EMNIST geometry. |
| **Shadow & Bleed-Through Removal** | `MORPH_CLOSE` (`51×51`) + Gaussian blur divides out shadows; `clean_notes_ink()` applies dual-threshold hysteresis (`delta >= 32` core ink vs `16 <= delta < 32` weak bleed-through). |
| **Form Routing Verification** | Distinguishes 4-fiducial forms, bordered Brainware cover sheets (crest + dividers + 11-cell Roll grid), and unstructured notes automatically. |
| **Logit Domain Masking** | Masks invalid class logits to `-inf` before softmax so `digits` fields never predict letters and `alpha` fields never predict digits. |

</details>
