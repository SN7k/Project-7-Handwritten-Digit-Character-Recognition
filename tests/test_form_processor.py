"""Integration tests for end-to-end form processing, sample generation, and exports."""

import csv
import io
import json

import cv2
import numpy as np

from src.config import DIGIT_LABELS, EMNIST_BALANCED_LABELS, FormPipelineConfig
from src.form_generator import generate_default_samples, generate_synthetic_filled_form
from src.form_processor import FormProcessor, export_records_csv, export_records_json
from src.inference import HandwritingRecognizer
from src.model import HandwritingCNN, save_checkpoint
from src.sequence_ocr import LinePrediction


def _build_temp_recognizer(tmp_path) -> HandwritingRecognizer:
    d_ckpt = tmp_path / "digit_cnn.pt"
    c_ckpt = tmp_path / "char_cnn.pt"
    save_checkpoint(HandwritingCNN(10), d_ckpt, DIGIT_LABELS, "mnist")
    save_checkpoint(HandwritingCNN(47), c_ckpt, EMNIST_BALANCED_LABELS, "emnist_balanced")
    return HandwritingRecognizer(digit_model_path=d_ckpt, char_model_path=c_ckpt)


def test_structured_form_segments_all_fields(tmp_path):
    values = {
        "Name_of_the_Candidate": "SHOMBHUNATH KARAN",
        "Registration_Number": "23013001548",
        "Roll_Number": "23010346688",
        "Programme": "BACHELOR OF COMPUTER APPLICATIONS HONOURS",
        "Semester": "7th",
        "Gender": "MALE",
        "Course_Code": "BCA77207 PR",
        "Course_Name": "IMAGE PROCESSING",
    }
    img, _ = generate_synthetic_filled_form(
        field_values=values,
        tilt_deg=2.5,
        shadow_strength=0.25,
        noise_sigma=4.0,
        seed=99,
    )

    recognizer = _build_temp_recognizer(tmp_path)
    processor = FormProcessor(recognizer=recognizer)
    res = processor.process_structured_form(img)

    assert res.mode == "structured_form"
    assert res.aligned is not None and res.aligned.aligned is True
    assert len(res.fields) == 8
    assert res.annotated_image.shape[:2] == (1500, 1200)

    by_name = {f.name: f for f in res.fields}
    for fname, expected in values.items():
        non_space_expected = len(expected.replace(" ", ""))
        assert len(by_name[fname].characters) == non_space_expected, (
            f"Mismatch on {fname}: got {len(by_name[fname].characters)} vs {non_space_expected}"
        )


def test_freeform_line_scanner_and_exports(tmp_path):
    canvas = np.full((220, 420, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "2026", (45, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (15, 15, 15), 5)
    cv2.putText(canvas, "ABC", (45, 185), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (15, 15, 15), 5)

    recognizer = _build_temp_recognizer(tmp_path)
    processor = FormProcessor(recognizer=recognizer)
    res = processor.process_freeform(canvas, field_type="alphanumeric")

    assert res.mode == "freeform"
    assert len(res.fields) == 2
    assert len(res.fields[0].characters) == 4
    assert len(res.fields[1].characters) == 3

    json_str = export_records_json([res.extracted_data])
    parsed = json.loads(json_str)
    assert "Line_1" in parsed and "Line_2" in parsed

    csv_str = export_records_csv([res.extracted_data])
    rows = list(csv.DictReader(io.StringIO(csv_str)))
    assert len(rows) == 1
    assert set(rows[0].keys()) == {"Line_1", "Line_2"}


def test_generate_default_samples_creates_expected_files(tmp_path):
    samples = generate_default_samples(output_dir=tmp_path)
    assert set(samples.keys()) == {
        "blank",
        "sample_clean",
        "sample_tilted_shadow",
        "sample_noisy_scan",
    }
    for path in samples.values():
        assert path.exists() and path.stat().st_size > 1000


def test_brainware_exam_cover_auto_detect_and_blue_ink(tmp_path):
    from pathlib import Path

    sample_path = Path("data/sample_forms/brainware_exam_cover.png")
    if not sample_path.exists():
        return
    img = cv2.imread(str(sample_path))
    recognizer = _build_temp_recognizer(tmp_path)
    processor = FormProcessor(recognizer=recognizer)
    res = processor.process_structured_form(img)

    assert res.aligned is not None and res.aligned.aligned is True
    assert len(res.fields) == 9
    by_name = {f.name: f for f in res.fields}
    assert len(by_name["Roll_Number"].characters) == 11
    assert len(by_name["Name"].characters) == 16


def test_auto_router_redirects_notebook_photo_to_freeform_notes(tmp_path):
    # Rectangular lined sheet on colored border (should NEVER false-match Brainware template)
    scene = np.full((900, 680, 3), (110, 50, 30), dtype=np.uint8)
    scene[55:855, 85:615] = (242, 242, 244)
    cv2.line(scene, (130, 75), (130, 835), (150, 150, 175), 2)
    cv2.putText(scene, "Graph Theory", (165, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (25, 30, 45), 4)
    cv2.putText(scene, "DFS vs BFS", (165, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (25, 30, 45), 4)

    recognizer = _build_temp_recognizer(tmp_path)
    cfg = FormPipelineConfig(use_cursive_ocr=False)
    processor = FormProcessor(recognizer=recognizer, config=cfg)
    res = processor.process_structured_form(scene)

    assert res.doc_type == "freeform_notes"
    assert res.mode == "freeform"
    assert res.preprocessing.page_cropped is True
    assert res.clean_scan_image is not None
    assert len(res.fields) >= 2


def test_brainware_3tier_hybrid_with_sequence_ocr(tmp_path):
    from pathlib import Path

    sample_path = Path("data/sample_forms/brainware_exam_cover.png")
    if not sample_path.exists():
        return

    class _FakeCursiveOCR:
        is_available = True
        is_loaded = True

        def recognize_lines(self, line_pairs, **kwargs):
            # Brainware has 7 cursive fields: Registration_Number (1 line), Programme (2 lines),
            # Semester (1 line), Gender (1 line), Date (1 line), Course_Code (1 line), Course_Name (1 line)
            preds = [
                "23013001548 of 2023-2024",
                "Bachelor of Computer",
                "Applications ( Honours )",
                "7th",
                "Male",
                "10 1/2 ( 2026",
                "BCAT7207 (Pr )",
                "Image Processing",
            ]
            return [
                LinePrediction(text=preds[i] if i < len(preds) else "", confidence=0.91)
                for i in range(len(line_pairs))
            ]

    img = cv2.imread(str(sample_path))
    recognizer = _build_temp_recognizer(tmp_path)
    processor = FormProcessor(recognizer=recognizer, sequence_ocr=_FakeCursiveOCR())
    res = processor.process_structured_form(img)

    assert res.doc_type == "brainware_form"
    assert res.extracted_data["Registration_Number"] == "23013001548 of 2023-2024"
    assert res.extracted_data["Programme"] == "Bachelor of Computer Applications (Honours)"
    assert res.extracted_data["Date"] == "10/12/2026"
    assert res.extracted_data["Course_Code"] == "BCA77207 (Pr)"
    assert len(next(f for f in res.fields if f.name == "Roll_Number").characters) == 11
    assert len(next(f for f in res.fields if f.name == "Name").characters) == 16
