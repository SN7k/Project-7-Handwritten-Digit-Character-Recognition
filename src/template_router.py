"""Verified document template routing and automatic fallback to freeform notes."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from src.config import BRAINWARE_TEMPLATE_PATH, DEFAULT_FORM_TEMPLATE_PATH
from src.form_generator import load_form_template
from src.preprocessing import PreprocessingResult
from src.segmentation import AlignedForm, align_form_by_border, align_form_by_fiducials


@dataclass
class RouteDecision:
    """Result of verifying whether an input document matches a structured form or notes."""

    doc_type: str  # "fiducial_form" | "brainware_form" | "freeform_notes"
    aligned: Optional[AlignedForm]
    template: Optional[Dict]
    template_name: str
    confidence: float


def verify_brainware_signature(aligned_gray: np.ndarray, threshold: float = 0.55) -> float:
    """Verify structural landmarks specific to the Brainware University Exam Cover Sheet.

    Checks four layout invariants in the 1248x1248 normalized frame so generic rectangular
    notebook photos never false-match the form template:
      1. Top-left Brainware circular crest region has dense logo strokes.
      2. Horizontal header divider rule beneath university title (~y=220..255).
      3. Bottom/middle box divider rule above Roll Number (~y=655..705).
      4. Neutral horizontal bars bounding the 11-cell Roll Number grid (~y=720..784).
    """
    h, w = aligned_gray.shape[:2]
    if h < 900 or w < 900:
        return 0.0

    # Resize defensively to 1248x1248 reference if needed
    ref = (
        aligned_gray
        if (h == 1248 and w == 1248)
        else cv2.resize(aligned_gray, (1248, 1248), interpolation=cv2.INTER_AREA)
    )

    score = 0.0

    # 1. Crest logo ink density top-left [75:210, 115:255]
    crest = ref[75:210, 115:255]
    crest_density = float(np.mean(crest < 195))
    if 0.05 <= crest_density <= 0.58:
        score += 0.25

    # 2. Header bottom border line across upper table top (~y=225..260, x=90..1155)
    hdr_band = ref[225:262, 90:1155] < 190
    if float(np.max(np.mean(hdr_band, axis=1))) >= 0.60:
        score += 0.25

    # 3. Horizontal Roll Number table divider (~y=655..702, x=605..1160)
    mid_band = ref[655:702, 605:1160] < 190
    if float(np.max(np.mean(mid_band, axis=1))) >= 0.55:
        score += 0.25

    # 4. Roll Number 11-cell grid box borders (~y=718..786, x=622..1156)
    roll_top = ref[718:738, 622:1156] < 190
    roll_bot = ref[766:788, 622:1156] < 190
    roll_band = (ref[726:776, 622:1156] < 185).astype(np.uint8) * 255
    col_cov = np.mean(roll_band > 0, axis=0)
    vert_peaks = int(np.sum(col_cov > 0.55))
    if (
        float(np.max(np.mean(roll_top, axis=1))) >= 0.50
        and float(np.max(np.mean(roll_bot, axis=1))) >= 0.50
        and vert_peaks >= 6
    ):
        score += 0.25

    return round(score, 3)


def route_document(
    prep: PreprocessingResult,
    template_path: Optional[Path] = None,
    strict_verification: bool = True,
) -> RouteDecision:
    """Route a preprocessed document to an explicit template, auto-matched form, or notes mode."""
    if template_path is not None:
        template = load_form_template(template_path)
        name = template.get("template_name", template_path.stem)
        if template.get("alignment") == "border":
            aligned = align_form_by_border(
                prep.binary_clean,
                prep.grayscale,
                template,
                color=prep.original,
            )
            return RouteDecision(
                doc_type="brainware_form" if aligned.aligned else "freeform_notes",
                aligned=aligned,
                template=template,
                template_name=name,
                confidence=1.0 if aligned.aligned else 0.0,
            )
        aligned = align_form_by_fiducials(prep.deskewed_binary, prep.deskewed_gray, template)
        return RouteDecision(
            doc_type="fiducial_form",
            aligned=aligned,
            template=template,
            template_name=name,
            confidence=1.0 if aligned.aligned else 0.0,
        )

    # 1. Check 4-fiducial Registration Form first (strict geometric corner markers)
    fid_template = load_form_template(DEFAULT_FORM_TEMPLATE_PATH)
    fid_aligned = align_form_by_fiducials(prep.deskewed_binary, prep.deskewed_gray, fid_template)
    if fid_aligned.aligned:
        return RouteDecision(
            doc_type="fiducial_form",
            aligned=fid_aligned,
            template=fid_template,
            template_name=fid_template.get("template_name", "Candidate Registration Form"),
            confidence=0.98,
        )

    # 2. Check Brainware Exam Cover Sheet with structural signature verification
    if BRAINWARE_TEMPLATE_PATH.exists():
        bw_template = load_form_template(BRAINWARE_TEMPLATE_PATH)
        bw_aligned = align_form_by_border(
            prep.binary_clean,
            prep.grayscale,
            bw_template,
            color=prep.original,
        )
        if bw_aligned.aligned:
            sig_score = verify_brainware_signature(bw_aligned.gray)
            if (not strict_verification) or sig_score >= 0.75:
                return RouteDecision(
                    doc_type="brainware_form",
                    aligned=bw_aligned,
                    template=bw_template,
                    template_name=bw_template.get("template_name", "Brainware University Exam Cover Sheet"),
                    confidence=sig_score,
                )

    # 3. Unstructured / Freeform handwritten notes fallback
    return RouteDecision(
        doc_type="freeform_notes",
        aligned=None,
        template=None,
        template_name="Freeform Handwritten Notes",
        confidence=1.0,
    )
