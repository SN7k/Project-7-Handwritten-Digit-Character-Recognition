"""Starlette ASGI backend serving the Apple/Google Scan style UI and recognition API."""

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import (
    CHAR_MODEL_PATH,
    DEFAULT_FORM_TEMPLATE_PATH,
    DIGIT_MODEL_PATH,
    FIGURES_DIR,
    FormPipelineConfig,
    METRICS_DIR,
    PreprocessingConfig,
    PROJECT_ROOT,
    SAMPLE_FORMS_DIR,
    SegmentationConfig,
    ensure_project_dirs,
)
from src.form_generator import generate_default_samples, generate_synthetic_filled_form
from src.form_processor import FormProcessingResult, FormProcessor
from src.inference import HandwritingRecognizer
from src.sequence_ocr import CursiveLineOCR

WEB_DIR = PROJECT_ROOT / "web"

_RECOGNIZER: Optional[HandwritingRecognizer] = None
_SEQUENCE_OCR: Optional[CursiveLineOCR] = None


def get_recognizer() -> HandwritingRecognizer:
    """Lazily load and cache DigitCNN and CharCNN checkpoints."""
    global _RECOGNIZER
    if _RECOGNIZER is None:
        _RECOGNIZER = HandwritingRecognizer(
            digit_model_path=DIGIT_MODEL_PATH,
            char_model_path=CHAR_MODEL_PATH,
        )
    return _RECOGNIZER


def get_sequence_ocr() -> CursiveLineOCR:
    """Lazily instantiate cached IAM-domain TrOCR recognizer."""
    global _SEQUENCE_OCR
    if _SEQUENCE_OCR is None:
        _SEQUENCE_OCR = CursiveLineOCR(auto_load=False)
    return _SEQUENCE_OCR


def reload_recognizer() -> HandwritingRecognizer:
    """Force reload of model checkpoints from disk."""
    global _RECOGNIZER, _SEQUENCE_OCR
    _RECOGNIZER = HandwritingRecognizer(
        digit_model_path=DIGIT_MODEL_PATH,
        char_model_path=CHAR_MODEL_PATH,
    )
    _SEQUENCE_OCR = CursiveLineOCR(auto_load=False)
    return _RECOGNIZER


def _ensure_text_sample(path: Path) -> None:
    """Create a clean multi-line separated handwriting sample for Text Recognition mode."""
    if path.exists():
        return
    canvas = np.full((340, 820, 3), 248, dtype=np.uint8)
    cv2.putText(canvas, "SHOMBHUNATH", (55, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (22, 24, 34), 6, cv2.LINE_AA)
    cv2.putText(canvas, "BCA77207  23010346688", (55, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (22, 24, 34), 5, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def ensure_samples() -> Dict[str, Path]:
    """Ensure blank and sample test forms exist on disk."""
    ensure_project_dirs()
    expected = {
        "blank": SAMPLE_FORMS_DIR / "student_form_blank.png",
        "sample_clean": SAMPLE_FORMS_DIR / "sample_clean.png",
        "sample_tilted_shadow": SAMPLE_FORMS_DIR / "sample_tilted_shadow.png",
        "sample_noisy_scan": SAMPLE_FORMS_DIR / "sample_noisy_scan.png",
        "sample_text": SAMPLE_FORMS_DIR / "sample_text.png",
    }
    if not all(expected[k].exists() for k in ("blank", "sample_clean", "sample_tilted_shadow", "sample_noisy_scan")):
        generate_default_samples(DEFAULT_FORM_TEMPLATE_PATH, SAMPLE_FORMS_DIR)
    _ensure_text_sample(expected["sample_text"])
    return expected


def _encode_png_b64(img: np.ndarray, max_dim: int = 1280) -> str:
    """Encode a BGR or grayscale image to a base64 PNG data URL."""
    out = img
    h, w = out.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        out = cv2.resize(out, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        raise ValueError("Failed to encode image buffer.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _parse_pipeline_config(raw_settings: Optional[str]) -> tuple[FormPipelineConfig, bool]:
    """Parse UI settings JSON payload into FormPipelineConfig and uppercase flag."""
    data: Dict[str, Any] = {}
    if raw_settings:
        try:
            data = json.loads(raw_settings)
        except json.JSONDecodeError:
            data = {}

    prep = PreprocessingConfig(
        denoise_method=str(data.get("denoise_method", "bilateral")),
        denoise_strength=int(data.get("denoise_strength", 5)),
        binarize_method=str(data.get("binarize_method", "adaptive")),
        adaptive_block_size=int(data.get("adaptive_block_size", 25)),
        adaptive_c=int(data.get("adaptive_c", 12)),
        sauvola_window=int(data.get("adaptive_block_size", 25)),
        remove_shadows=bool(data.get("remove_shadows", True)),
        deskew=bool(data.get("deskew", True)),
        morph_cleanup=bool(data.get("morph_cleanup", True)),
        auto_crop_page=bool(data.get("auto_crop_page", True)),
        suppress_bleed_through=bool(data.get("suppress_bleed_through", True)),
    )
    seg = SegmentationConfig(
        merge_broken_vertical=bool(data.get("merge_broken_vertical", True)),
        split_touching_chars=bool(data.get("split_touching_chars", True)),
        remove_ruled_lines=bool(data.get("remove_ruled_lines", True)),
    )
    cfg = FormPipelineConfig(
        preprocessing=prep,
        segmentation=seg,
        confidence_threshold=float(data.get("confidence_threshold", 0.70)),
        prefer_digit_model=bool(data.get("prefer_digit_model", True)),
        use_cursive_ocr=bool(data.get("use_cursive_ocr", True)),
        overlay_style=str(data.get("overlay_style", "purple")),
    )
    uppercase_alpha = bool(data.get("uppercase_alpha", False))
    return cfg, uppercase_alpha


def _serialize_result(result: FormProcessingResult) -> Dict[str, Any]:
    """Serialize FormProcessingResult into JSON-ready payload with 5 visual stages."""
    prep = result.preprocessing
    if result.binarized_view is not None:
        binarized_view = result.binarized_view
    elif result.aligned is not None and result.aligned.aligned:
        binarized_view = result.aligned.binary
    else:
        binarized_view = prep.deskewed_binary
    grayscale_view = (
        result.aligned.gray
        if (result.aligned is not None and result.aligned.aligned)
        else prep.grayscale
    )

    clean_scan_img = (
        result.clean_scan_image
        if result.clean_scan_image is not None
        else (prep.clean_scan if prep.clean_scan is not None else prep.deskewed_gray)
    )

    stages = {
        "original": _encode_png_b64(prep.original),
        "grayscale": _encode_png_b64(grayscale_view),
        "denoised": _encode_png_b64(prep.denoised),
        "binarized": _encode_png_b64(binarized_view),
        "segmented": _encode_png_b64(result.annotated_image),
    }

    fields_payload: List[Dict[str, Any]] = []
    total_chars = 0
    for fld in result.fields:
        total_chars += len(fld.characters)
        chars_payload = [
            {
                "char": ch.char,
                "confidence": round(ch.confidence, 4),
                "low_confidence": ch.low_confidence,
                "top_k": [[lbl, round(p, 4)] for lbl, p in ch.top_k],
                "patch": _encode_png_b64(ch.patch, max_dim=56),
            }
            for ch in fld.characters
        ]
        fields_payload.append(
            {
                "name": fld.name,
                "label": fld.label.title() if fld.label.isupper() else fld.label,
                "field_type": fld.field_type,
                "text": fld.text,
                "mean_confidence": round(fld.mean_confidence, 4),
                "characters": chars_payload,
            }
        )

    return {
        "mode": result.mode,
        "doc_type": result.doc_type,
        "template_name": result.template_name,
        "stages": stages,
        "clean_scan": _encode_png_b64(clean_scan_img, max_dim=1600),
        "fields": fields_payload,
        "extracted_data": result.extracted_data,
        "meta": {
            "skew_angle": prep.skew_angle,
            "aligned": bool(result.aligned and result.aligned.aligned),
            "page_cropped": bool(prep.page_cropped),
            "total_chars": total_chars,
            "overall_confidence": round(result.overall_confidence, 4),
            "models_available": result.models_available,
        },
    }


async def index_page(request: Request) -> Response:
    """Serve the single-page web frontend."""
    return FileResponse(WEB_DIR / "index.html")


async def api_health(request: Request) -> JSONResponse:
    """Return model load status and available sample forms."""
    samples = ensure_samples()
    rec = get_recognizer()
    seq = get_sequence_ocr()
    return JSONResponse(
        {
            "status": "ok",
            "pid": os.getpid(),
            "models": {
                "digit_loaded": rec.has_digit_model,
                "char_loaded": rec.has_char_model,
                "trocr_available": seq.is_available,
                "trocr_loaded": seq.is_loaded,
                "digit_val_acc": rec.digit_metrics.get("best_val_acc"),
                "char_val_acc": rec.char_metrics.get("best_val_acc"),
            },
            "samples": [
                {"key": "sample_clean", "label": "Clean Scan"},
                {"key": "sample_tilted_shadow", "label": "Tilted & Shadow"},
                {"key": "sample_noisy_scan", "label": "Noisy Scan"},
            ],
            "blank_available": samples["blank"].exists(),
        }
    )


async def api_reload_models(request: Request) -> JSONResponse:
    """Reload model checkpoints from disk."""
    rec = reload_recognizer()
    return JSONResponse(
        {
            "digit_loaded": rec.has_digit_model,
            "char_loaded": rec.has_char_model,
        }
    )


async def api_scan(request: Request) -> JSONResponse:
    """Run preprocessing, segmentation, and recognition on an uploaded image or sample."""
    samples = ensure_samples()
    form = await request.form()

    mode = str(form.get("mode", "structured"))
    field_type = str(form.get("field_type", "alphanumeric"))
    sample_key = str(form.get("sample_key", "sample_clean"))
    settings_raw = form.get("settings")
    cfg, uppercase_alpha = _parse_pipeline_config(
        settings_raw if isinstance(settings_raw, str) else None
    )

    upload = form.get("file")
    image: Optional[np.ndarray] = None
    if upload is not None and hasattr(upload, "read"):
        raw_bytes = await upload.read()
        if raw_bytes:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            image = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if image is None:
        if sample_key not in samples:
            return JSONResponse({"error": f"Unknown sample key: {sample_key}"}, status_code=400)
        image = cv2.imread(str(samples[sample_key]))

    if image is None:
        return JSONResponse({"error": "Could not load or decode input image."}, status_code=400)

    processor = FormProcessor(
        recognizer=get_recognizer(),
        sequence_ocr=get_sequence_ocr(),
        config=cfg,
    )
    if mode == "freeform":
        res = processor.process_freeform(
            image,
            field_type=field_type,
            uppercase_alpha=uppercase_alpha,
        )
    else:
        res = processor.process_structured_form(
            image,
            template_path=None,
            uppercase_alpha=uppercase_alpha,
        )

    return JSONResponse(_serialize_result(res))


async def api_scan_synthetic(request: Request) -> JSONResponse:
    """Generate a synthetic degraded form from custom field values and scan it."""
    body = await request.json()
    values = body.get("field_values", {})
    tilt_deg = float(body.get("tilt_deg", 3.0))
    shadow_strength = float(body.get("shadow_strength", 0.30))
    noise_sigma = float(body.get("noise_sigma", 8.0))
    settings_obj = body.get("settings")
    cfg, uppercase_alpha = _parse_pipeline_config(
        json.dumps(settings_obj) if isinstance(settings_obj, dict) else None
    )

    img, _ = generate_synthetic_filled_form(
        field_values=values,
        template_path=DEFAULT_FORM_TEMPLATE_PATH,
        tilt_deg=tilt_deg,
        shadow_strength=shadow_strength,
        noise_sigma=noise_sigma,
        salt_pepper_prob=0.002 if noise_sigma > 0 else 0.0,
    )
    processor = FormProcessor(
        recognizer=get_recognizer(),
        sequence_ocr=get_sequence_ocr(),
        config=cfg,
    )
    res = processor.process_structured_form(
        img,
        template_path=DEFAULT_FORM_TEMPLATE_PATH,
        uppercase_alpha=uppercase_alpha,
    )
    return JSONResponse(_serialize_result(res))


async def api_scan_batch(request: Request) -> JSONResponse:
    """Process multiple uploaded form or text images in one batch request."""
    form = await request.form()
    mode = str(form.get("mode", "structured"))
    field_type = str(form.get("field_type", "alphanumeric"))
    settings_raw = form.get("settings")
    cfg, uppercase_alpha = _parse_pipeline_config(
        settings_raw if isinstance(settings_raw, str) else None
    )

    uploads = [u for u in form.getlist("files") if hasattr(u, "read")]
    if not uploads:
        return JSONResponse({"error": "No image files provided."}, status_code=400)

    processor = FormProcessor(
        recognizer=get_recognizer(),
        sequence_ocr=get_sequence_ocr(),
        config=cfg,
    )
    items: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for idx, upload in enumerate(uploads):
        filename = getattr(upload, "filename", None) or f"image_{idx + 1}.png"
        raw_bytes = await upload.read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size > 0 else None
        if image is None:
            errors.append({"filename": filename, "error": "Could not decode image."})
            continue

        if mode == "freeform":
            res = processor.process_freeform(
                image,
                field_type=field_type,
                uppercase_alpha=uppercase_alpha,
            )
        else:
            res = processor.process_structured_form(
                image,
                template_path=None,
                uppercase_alpha=uppercase_alpha,
            )
        payload = _serialize_result(res)
        payload["filename"] = filename
        items.append(payload)

    return JSONResponse({"items": items, "errors": errors})


async def api_blank_form(request: Request) -> Response:
    """Serve the printable blank form PNG."""
    samples = ensure_samples()
    return FileResponse(
        samples["blank"],
        media_type="image/png",
        filename="student_form_blank.png",
    )


async def api_reports(request: Request) -> JSONResponse:
    """Return Colab training evaluation metrics and figure URLs."""
    ensure_project_dirs()
    metrics: List[Dict[str, Any]] = []
    if METRICS_DIR.exists():
        for mf in sorted(METRICS_DIR.glob("*_eval.json")):
            data = json.loads(mf.read_text(encoding="utf-8"))
            metrics.append(
                {
                    "dataset": data["dataset"],
                    "num_samples": data["num_samples"],
                    "test_accuracy": data["test_accuracy"],
                    "macro_f1": data["macro_f1"],
                    "weighted_f1": data["weighted_f1"],
                }
            )

    figures: List[Dict[str, str]] = []
    if FIGURES_DIR.exists():
        for fp in sorted(FIGURES_DIR.glob("*.png")):
            figures.append(
                {
                    "name": fp.stem.replace("_", " ").title(),
                    "filename": fp.name,
                    "url": f"/reports-files/{fp.name}",
                }
            )

    return JSONResponse({"metrics": metrics, "figures": figures})


ensure_project_dirs()
ensure_samples()

routes = [
    Route("/", index_page),
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/reload-models", api_reload_models, methods=["POST"]),
    Route("/api/scan", api_scan, methods=["POST"]),
    Route("/api/scan-batch", api_scan_batch, methods=["POST"]),
    Route("/api/scan-synthetic", api_scan_synthetic, methods=["POST"]),
    Route("/api/blank-form", api_blank_form, methods=["GET"]),
    Route("/api/reports", api_reports, methods=["GET"]),
    Mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="assets"),
    Mount("/reports-files", StaticFiles(directory=str(FIGURES_DIR)), name="reports_files"),
]

web_app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    print("Starting Document Scan UI at http://127.0.0.1:8000")
    uvicorn.run(web_app, host="127.0.0.1", port=8000, log_level="info")
