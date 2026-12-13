"""End-to-end automated form processing and structured JSON/CSV export."""

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import BRAINWARE_TEMPLATE_PATH, DEFAULT_FORM_TEMPLATE_PATH, FormPipelineConfig
from src.form_generator import load_form_template
from src.inference import CharPrediction, HandwritingRecognizer
from src.postprocess import format_form_field, format_notes_line
from src.preprocessing import (
    PreprocessingResult,
    build_clean_scan_image,
    extract_colored_ink,
    preprocess_document,
)
from src.segmentation import (
    AlignedForm,
    SegmentedCharacter,
    remove_ruled_lines,
    segment_characters,
    segment_lines,
    strip_box_borders,
)
from src.sequence_ocr import CursiveLineOCR
from src.template_router import route_document


@dataclass
class CharacterResult:
    """Recognized character with bounding box and confidence metadata."""

    char: str
    confidence: float
    global_bbox: Tuple[int, int, int, int]
    patch: np.ndarray
    top_k: List[Tuple[str, float]]
    low_confidence: bool


@dataclass
class FieldResult:
    """Extracted value and per-character breakdown for one form field."""

    name: str
    label: str
    field_type: str
    text: str
    mean_confidence: float
    low_confidence_count: int
    characters: List[CharacterResult] = field(default_factory=list)


@dataclass
class FormProcessingResult:
    """Full output of processing a scanned form or freeform document."""

    mode: str  # "structured_form" or "freeform"
    preprocessing: PreprocessingResult
    aligned: Optional[AlignedForm]
    fields: List[FieldResult]
    extracted_data: Dict[str, str]
    annotated_image: np.ndarray
    overall_confidence: float
    models_available: bool
    binarized_view: Optional[np.ndarray] = None
    doc_type: str = "structured_form"
    template_name: str = ""
    clean_scan_image: Optional[np.ndarray] = None


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    radius: int = 6,
) -> None:
    """Draw a smooth rounded rectangle onto an OpenCV BGR image."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(1, min(radius, (x2 - x1) // 3, (y2 - y1) // 3))
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, lineType=cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, lineType=cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, lineType=cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, lineType=cv2.LINE_AA)


def _draw_annotated_overlay(
    base_gray_or_bgr: np.ndarray,
    fields: List[FieldResult],
    template: Optional[Dict] = None,
    confidence_threshold: float = 0.70,
    overlay_style: str = "purple",
) -> np.ndarray:
    """Draw segmented character bounding boxes onto the document."""
    if base_gray_or_bgr.ndim == 2:
        vis = cv2.cvtColor(base_gray_or_bgr, cv2.COLOR_GRAY2BGR)
    else:
        vis = base_gray_or_bgr.copy()

    h_img, w_img = vis.shape[:2]
    purple_bgr = (245, 71, 107)  # #6B47F5

    if overlay_style == "confidence" and template is not None:
        for fld in template.get("fields", []):
            x1, y1, x2, y2 = fld["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (210, 140, 40), 2)

    for fld_res in fields:
        for ch in fld_res.characters:
            x, y, w, h = ch.global_bbox
            pad = 4
            px1 = max(0, x - pad)
            py1 = max(0, y - pad)
            px2 = min(w_img - 1, x + w + pad)
            py2 = min(h_img - 1, y + h + pad)

            if overlay_style == "purple":
                _draw_rounded_rect(vis, (px1, py1), (px2, py2), purple_bgr, thickness=2, radius=6)
            else:
                color = (0, 165, 255) if ch.low_confidence else (34, 175, 76)
                if ch.char == "?":
                    color = (180, 120, 40)
                cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
                label_y = max(18, y - 6)
                cv2.putText(
                    vis,
                    ch.char,
                    (x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                    lineType=cv2.LINE_AA,
                )

    return vis


def _assemble_text(
    segments: List[SegmentedCharacter],
    preds: List[CharPrediction],
    preserve_spaces: bool = True,
) -> str:
    """Join predicted characters into clean field text respecting word gaps."""
    parts: List[str] = []
    for seg, pred in zip(segments, preds):
        if preserve_spaces and seg.space_before and parts:
            parts.append(" ")
        parts.append(pred.label)
    return "".join(parts)


def _build_cursive_char_results(
    text: str,
    confidence: float,
    segments: List[SegmentedCharacter],
    fallback_box: Tuple[int, int, int, int],
    conf_thresh: float,
) -> Tuple[List[CharacterResult], int]:
    """Build displayable per-character metadata for cursive fields predicted at line level."""
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return [], 0

    is_low = confidence < conf_thresh
    results: List[CharacterResult] = []
    empty_patch = np.zeros((28, 28), dtype=np.uint8)
    for idx, ch in enumerate(chars):
        if segments:
            seg = segments[min(idx, len(segments) - 1)]
            bbox = seg.global_bbox
            patch = seg.patch
        else:
            bbox = fallback_box
            patch = empty_patch
        results.append(
            CharacterResult(
                char=ch,
                confidence=confidence,
                global_bbox=bbox,
                patch=patch,
                top_k=[(ch, confidence)],
                low_confidence=is_low,
            )
        )
    low_count = len(results) if is_low else 0
    return results, low_count


def _line_has_cursive_words(roi_bin: np.ndarray) -> bool:
    """Detect connected cursive strokes vs cleanly separated individual block/digit characters."""
    h, w = roi_bin.shape[:2]
    if h < 10 or w < 20 or np.count_nonzero(roi_bin) == 0:
        return False
    num, _, stats, _ = cv2.connectedComponentsWithStats(roi_bin, connectivity=8)
    wide_word_count = 0
    for idx in range(1, num):
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 24 or ch < 8:
            continue
        if cw >= max(42, int(ch * 1.45)):
            wide_word_count += 1
    return wide_word_count >= 1


class FormProcessor:
    """Orchestrates preprocessing, alignment, segmentation, and 3-tier hybrid recognition."""

    def __init__(
        self,
        recognizer: Optional[HandwritingRecognizer] = None,
        sequence_ocr: Optional[CursiveLineOCR] = None,
        config: Optional[FormPipelineConfig] = None,
    ) -> None:
        self.recognizer = recognizer or HandwritingRecognizer()
        self.sequence_ocr = sequence_ocr or CursiveLineOCR(auto_load=False)
        self.config = config or FormPipelineConfig()

    def process_structured_form(
        self,
        image: np.ndarray,
        template_path: Optional[Path] = None,
        uppercase_alpha: bool = False,
    ) -> FormProcessingResult:
        """Process a scanned form image, or auto-route unstructured notes to line transcription."""
        prep = preprocess_document(image, self.config.preprocessing)
        decision = route_document(prep, template_path=template_path)

        # Automatic fallback: unstructured notebook photos uploaded in Document Scan route to notes mode
        if template_path is None and decision.doc_type == "freeform_notes":
            return self.process_freeform_from_prep(
                prep,
                field_type="alphanumeric",
                uppercase_alpha=uppercase_alpha,
            )

        template = decision.template or load_form_template(DEFAULT_FORM_TEMPLATE_PATH)
        aligned = decision.aligned
        work_binary = aligned.binary
        if template.get("prefer_colored_ink", False) and aligned.color is not None:
            colored_ink = extract_colored_ink(aligned.color)
            if colored_ink is not None:
                work_binary = colored_ink

        work_gray = aligned.gray
        prefer_color = bool(template.get("prefer_colored_ink", False))
        cursive_gray_base = (
            (255 - work_binary) if prefer_color else build_clean_scan_image(work_gray, work_binary)
        )
        overlay_base = aligned.color if aligned.color is not None else work_gray
        work_h, work_w = work_binary.shape[:2]

        # Prepare per-field ROIs and batch all cursive lines for fast single-pass TrOCR inference
        cursive_available = self.config.use_cursive_ocr and self.sequence_ocr.is_available
        staged_fields = []
        cursive_line_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        cursive_slices: Dict[int, Tuple[int, int]] = {}

        for idx, fld in enumerate(template["fields"]):
            x1, y1, x2, y2 = fld["box"]
            inset = int(fld.get("inset", 10))
            rx1 = max(0, min(work_w - 1, x1 + inset))
            ry1 = max(0, min(work_h - 1, y1 + inset))
            rx2 = max(rx1 + 1, min(work_w, x2 - inset))
            ry2 = max(ry1 + 1, min(work_h, y2 - inset))

            roi_bin = work_binary[ry1:ry2, rx1:rx2]
            roi_gray = cursive_gray_base[ry1:ry2, rx1:rx2]
            field_type = fld.get("field_type", "alphanumeric")
            ocr_tier = fld.get("ocr_tier", "auto")

            segments = segment_characters(
                roi_bin,
                config=self.config.segmentation,
                origin_offset=(rx1, ry1),
            )

            use_cursive = (ocr_tier == "cursive") and cursive_available
            if use_cursive:
                roi_stripped = strip_box_borders(roi_bin) if self.config.segmentation.strip_box_borders else roi_bin
                raw_lines = segment_lines(roi_stripped, min_line_height=8, pad=4)
                line_stats: List[Tuple[Tuple[int, int], int, int]] = []
                for ly1, ly2 in raw_lines:
                    sub = roi_stripped[ly1:ly2, :]
                    nz = int(np.count_nonzero(sub))
                    ys = np.where(np.any(sub > 0, axis=1))[0]
                    yspan = int(ys[-1] - ys[0] + 1) if len(ys) > 0 else 0
                    line_stats.append(((ly1, ly2), nz, yspan))

                max_nz = max((st[1] for st in line_stats), default=0)
                valid_lines = [
                    pair
                    for pair, nz, yspan in line_stats
                    if nz >= max(85, int(max_nz * 0.35)) and yspan >= 22
                ]
                if not valid_lines and line_stats:
                    best_pair, best_nz, _ = max(line_stats, key=lambda st: st[1])
                    if best_nz >= 40:
                        valid_lines = [best_pair]

                s_idx = len(cursive_line_pairs)
                for ly1, ly2 in valid_lines:
                    cursive_line_pairs.append((roi_stripped[ly1:ly2, :], roi_gray[ly1:ly2, :]))
                cursive_slices[idx] = (s_idx, len(cursive_line_pairs))

            staged_fields.append((idx, fld, field_type, use_cursive, (rx1, ry1, rx2 - rx1, ry2 - ry1), segments))

        cursive_preds = (
            self.sequence_ocr.recognize_lines(
                cursive_line_pairs,
                max_chunk_width=540,
                min_line_ink=85,
                min_chunk_confidence=0.25,
            )
            if cursive_line_pairs
            else []
        )

        field_results: List[FieldResult] = []
        extracted: Dict[str, str] = {}
        all_confs: List[float] = []

        for idx, fld, field_type, use_cursive, box_xywh, segments in staged_fields:
            if use_cursive:
                s_idx, e_idx = cursive_slices[idx]
                line_preds = [p for p in cursive_preds[s_idx:e_idx] if p.text]
                raw_text = " ".join(p.text for p in line_preds).strip()
                text = format_form_field(fld["name"], field_type, raw_text)
                if uppercase_alpha:
                    text = text.upper()
                mean_conf = float(np.mean([p.confidence for p in line_preds])) if line_preds else 0.0
                char_results, low_count = _build_cursive_char_results(
                    text=text,
                    confidence=mean_conf,
                    segments=segments,
                    fallback_box=box_xywh,
                    conf_thresh=self.config.confidence_threshold,
                )
                for c in char_results:
                    all_confs.append(c.confidence)
            else:
                preds = self.recognizer.predict_patches(
                    [s.patch for s in segments],
                    field_type=field_type,
                    prefer_digit_model=self.config.prefer_digit_model,
                    uppercase_alpha=uppercase_alpha,
                )
                preserve_spaces = field_type != "digits"
                text = _assemble_text(segments, preds, preserve_spaces=preserve_spaces)

                char_results = []
                low_count = 0
                for seg, pred in zip(segments, preds):
                    is_low = pred.confidence < self.config.confidence_threshold
                    if is_low:
                        low_count += 1
                    all_confs.append(pred.confidence)
                    char_results.append(
                        CharacterResult(
                            char=pred.label,
                            confidence=pred.confidence,
                            global_bbox=seg.global_bbox,
                            patch=seg.patch,
                            top_k=pred.top_k,
                            low_confidence=is_low,
                        )
                    )
                mean_conf = float(np.mean([c.confidence for c in char_results])) if char_results else 0.0

            field_results.append(
                FieldResult(
                    name=fld["name"],
                    label=fld.get("label", fld["name"]),
                    field_type=field_type,
                    text=text,
                    mean_confidence=mean_conf,
                    low_confidence_count=low_count,
                    characters=char_results,
                )
            )
            extracted[fld["name"]] = text

        annotated = _draw_annotated_overlay(
            overlay_base,
            fields=field_results,
            template=template,
            confidence_threshold=self.config.confidence_threshold,
            overlay_style=self.config.overlay_style,
        )
        overall_conf = float(np.mean(all_confs)) if all_confs else 0.0
        models_ok = self.recognizer.has_any_model or bool(cursive_line_pairs)

        return FormProcessingResult(
            mode="structured_form",
            preprocessing=prep,
            aligned=aligned,
            fields=field_results,
            extracted_data=extracted,
            annotated_image=annotated,
            overall_confidence=overall_conf,
            models_available=models_ok,
            binarized_view=work_binary,
            doc_type=decision.doc_type,
            template_name=decision.template_name,
            clean_scan_image=prep.clean_scan,
        )

    def process_freeform(
        self,
        image: np.ndarray,
        field_type: str = "alphanumeric",
        uppercase_alpha: bool = False,
    ) -> FormProcessingResult:
        """Process an arbitrary handwritten line/note scan without a form template."""
        prep = preprocess_document(image, self.config.preprocessing)
        return self.process_freeform_from_prep(
            prep=prep,
            field_type=field_type,
            uppercase_alpha=uppercase_alpha,
        )

    def process_freeform_from_prep(
        self,
        prep: PreprocessingResult,
        field_type: str = "alphanumeric",
        uppercase_alpha: bool = False,
    ) -> FormProcessingResult:
        """Run hybrid line transcription on an already preprocessed & cropped document."""
        binary = (
            remove_ruled_lines(prep.deskewed_binary)
            if self.config.segmentation.remove_ruled_lines
            else prep.deskewed_binary
        )
        lines = segment_lines(
            binary,
            min_line_height=max(10, self.config.segmentation.min_char_height),
            pad=3,
        )
        if not lines and np.count_nonzero(binary) > 0:
            lines = [(0, binary.shape[0])]

        clean_scan = (
            prep.clean_scan
            if prep.clean_scan is not None
            else build_clean_scan_image(prep.deskewed_gray, binary)
        )

        # Decide whether this document uses cursive sequence OCR (notes/sentences) or isolated CNN chars
        has_cursive = prep.page_cropped or any(
            _line_has_cursive_words(binary[y1:y2, :]) for (y1, y2) in lines
        )
        use_seq_ocr = (
            self.config.use_cursive_ocr
            and field_type == "alphanumeric"
            and has_cursive
            and self.sequence_ocr.is_available
        )

        field_results: List[FieldResult] = []
        extracted: Dict[str, str] = {}
        all_confs: List[float] = []

        if use_seq_ocr and lines:
            line_pairs = [(binary[y1:y2, :], clean_scan[y1:y2, :]) for y1, y2 in lines]
            seq_preds = self.sequence_ocr.recognize_lines(
                line_pairs,
                thicken_strokes=bool(prep.page_cropped),
            )
            line_counter = 0
            for (y1, y2), seq_pred in zip(lines, seq_preds):
                txt = format_notes_line(seq_pred.text)
                if uppercase_alpha:
                    txt = txt.upper()
                if not txt:
                    continue
                line_counter += 1
                roi_bin = binary[y1:y2, :]
                segs = segment_characters(
                    roi_bin,
                    config=self.config.segmentation,
                    origin_offset=(0, y1),
                )
                char_results, low_count = _build_cursive_char_results(
                    text=txt,
                    confidence=seq_pred.confidence,
                    segments=segs,
                    fallback_box=(0, y1, binary.shape[1], max(1, y2 - y1)),
                    conf_thresh=self.config.confidence_threshold,
                )
                for c in char_results:
                    all_confs.append(c.confidence)

                field_name = f"Line_{line_counter}"
                field_results.append(
                    FieldResult(
                        name=field_name,
                        label=f"Line {line_counter}",
                        field_type=field_type,
                        text=txt,
                        mean_confidence=seq_pred.confidence,
                        low_confidence_count=low_count,
                        characters=char_results,
                    )
                )
                extracted[field_name] = txt
        else:
            for idx, (y1, y2) in enumerate(lines, start=1):
                roi_bin = binary[y1:y2, :]
                segments = segment_characters(
                    roi_bin,
                    config=self.config.segmentation,
                    origin_offset=(0, y1),
                )
                if not segments:
                    continue

                preds = self.recognizer.predict_patches(
                    [s.patch for s in segments],
                    field_type=field_type,
                    prefer_digit_model=self.config.prefer_digit_model,
                    uppercase_alpha=uppercase_alpha,
                )
                text = _assemble_text(segments, preds, preserve_spaces=(field_type != "digits"))

                char_results = []
                low_count = 0
                for seg, pred in zip(segments, preds):
                    is_low = pred.confidence < self.config.confidence_threshold
                    if is_low:
                        low_count += 1
                    all_confs.append(pred.confidence)
                    char_results.append(
                        CharacterResult(
                            char=pred.label,
                            confidence=pred.confidence,
                            global_bbox=seg.global_bbox,
                            patch=seg.patch,
                            top_k=pred.top_k,
                            low_confidence=is_low,
                        )
                    )

                field_name = f"Line_{idx}"
                mean_conf = float(np.mean([c.confidence for c in char_results])) if char_results else 0.0
                field_results.append(
                    FieldResult(
                        name=field_name,
                        label=f"Line {idx}",
                        field_type=field_type,
                        text=text,
                        mean_confidence=mean_conf,
                        low_confidence_count=low_count,
                        characters=char_results,
                    )
                )
                extracted[field_name] = text

        annotated = _draw_annotated_overlay(
            prep.deskewed_gray,
            fields=field_results,
            template=None,
            confidence_threshold=self.config.confidence_threshold,
            overlay_style=self.config.overlay_style,
        )
        overall_conf = float(np.mean(all_confs)) if all_confs else 0.0
        models_ok = self.recognizer.has_any_model or use_seq_ocr

        return FormProcessingResult(
            mode="freeform",
            preprocessing=prep,
            aligned=None,
            fields=field_results,
            extracted_data=extracted,
            annotated_image=annotated,
            overall_confidence=overall_conf,
            models_available=models_ok,
            binarized_view=binary,
            doc_type="freeform_notes",
            template_name="Freeform Handwritten Notes",
            clean_scan_image=clean_scan,
        )


def export_records_json(records: List[Dict[str, str]]) -> str:
    """Serialize one or more extracted form dictionaries to pretty JSON."""
    return json.dumps(records if len(records) != 1 else records[0], indent=2)


def export_records_csv(records: List[Dict[str, str]]) -> str:
    """Serialize one or more extracted form dictionaries to CSV text."""
    if not records:
        return ""
    fieldnames: List[str] = []
    for rec in records:
        for key in rec.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()
