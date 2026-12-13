"""Tests for form alignment, character segmentation, merging/splitting, and 28x28 centering."""

import cv2
import numpy as np

from src.config import DEFAULT_FORM_TEMPLATE_PATH, SegmentationConfig
from src.form_generator import apply_scanner_artifacts, generate_blank_form, load_form_template
from src.preprocessing import binarize_image
from src.segmentation import (
    align_form_by_fiducials,
    normalize_character_patch,
    remove_ruled_lines,
    segment_characters,
    segment_lines,
    strip_box_borders,
)


def test_normalize_character_patch_preserves_aspect_and_centers():
    # Tall thin '1'-like bar: height=60, width=10
    patch = np.zeros((60, 10), dtype=np.uint8)
    patch[:, 2:8] = 255

    norm = normalize_character_patch(patch, inner_size=20, canvas_size=28)
    assert norm.shape == (28, 28)
    assert norm.dtype == np.uint8

    coords = np.column_stack(np.where(norm > 0))
    y_span = coords[:, 0].max() - coords[:, 0].min() + 1
    x_span = coords[:, 1].max() - coords[:, 1].min() + 1
    assert y_span >= 18
    assert x_span <= 10  # Aspect ratio preserved (not stretched to 20x20)

    # Mass stays centered around (14, 14)
    cy = float(coords[:, 0].mean())
    cx = float(coords[:, 1].mean())
    assert 11.5 <= cy <= 16.5
    assert 11.5 <= cx <= 16.5


def test_strip_box_borders_keeps_interior_text():
    roi = np.zeros((120, 360), dtype=np.uint8)
    # Draw outer box lines near edges
    cv2.rectangle(roi, (2, 2), (357, 117), 255, 3)
    cv2.putText(roi, "485", (60, 88), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 5)

    stripped = strip_box_borders(roi)
    assert np.count_nonzero(stripped[:6, 40:320]) == 0
    assert np.count_nonzero(stripped[30:95, 55:240]) > 200


def test_segment_characters_reading_order_and_spaces():
    roi = np.zeros((180, 520), dtype=np.uint8)
    cv2.putText(roi, "AB CD", (30, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 4)
    cv2.putText(roi, "12", (30, 155), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 4)

    lines = segment_lines(roi)
    assert len(lines) == 2

    segs = segment_characters(roi, SegmentationConfig(strip_box_borders=False))
    assert len(segs) == 6
    assert segs[0].line_index == 0
    assert segs[2].space_before is True  # Space between B and C
    assert segs[4].line_index == 1  # Second line starts with '1'


def test_merge_broken_vertical_and_split_touching():
    roi = np.zeros((110, 260), dtype=np.uint8)
    # Stem + separate dot above (like 'i')
    cv2.rectangle(roi, (30, 42), (38, 90), 255, -1)
    cv2.rectangle(roi, (30, 20), (38, 28), 255, -1)
    # Two wider components connected by a thin 1px bridge at bottom
    cv2.rectangle(roi, (90, 25), (118, 90), 255, 4)
    cv2.rectangle(roi, (124, 25), (152, 90), 255, 4)
    cv2.line(roi, (118, 88), (124, 88), 255, 2)
    # Reference normal width character
    cv2.rectangle(roi, (185, 25), (213, 90), 255, 4)

    segs = segment_characters(
        roi,
        SegmentationConfig(
            strip_box_borders=False,
            merge_broken_vertical=True,
            split_touching_chars=True,
        ),
    )
    assert len(segs) == 4  # 'i' merged + two touching boxes split + '0'


def test_fiducial_alignment_recovers_tilted_blank_form():
    template = load_form_template(DEFAULT_FORM_TEMPLATE_PATH)
    blank = generate_blank_form(DEFAULT_FORM_TEMPLATE_PATH)
    tilted = apply_scanner_artifacts(blank, tilt_deg=4.0, shadow_strength=0.25, seed=7)

    gray = cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY)
    binary = binarize_image(gray, method="adaptive", block_size=31, adaptive_c=15)
    aligned = align_form_by_fiducials(binary, gray, template)

    assert aligned.aligned is True
    assert aligned.binary.shape == (template["canvas_height"], template["canvas_width"])


def test_remove_ruled_lines_splits_notebook_rows():
    page = np.zeros((320, 420), dtype=np.uint8)
    # Draw notebook margin line + horizontal ruled lines
    cv2.line(page, (45, 10), (45, 310), 255, 2)
    cv2.line(page, (10, 95), (410, 95), 255, 2)
    cv2.line(page, (10, 195), (410, 195), 255, 2)
    # Draw two clean text rows above the ruled lines
    cv2.putText(page, "123", (80, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 4)
    cv2.putText(page, "456", (80, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 4)

    cleaned = remove_ruled_lines(page)
    lines = segment_lines(cleaned, min_line_height=12)
    assert len(lines) == 2
