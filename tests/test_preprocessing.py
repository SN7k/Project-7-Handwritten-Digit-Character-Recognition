"""Tests for image preprocessing, illumination cleanup, binarization, and deskewing."""

import cv2
import numpy as np
import pytest

from src.config import PreprocessingConfig
from src.preprocessing import (
    binarize_image,
    clean_binary_noise,
    clean_notes_ink,
    denoise_image,
    extract_paper_page,
    preprocess_document,
    remove_uneven_illumination,
    to_grayscale,
)


def test_to_grayscale_variants():
    bgr = np.zeros((32, 32, 3), dtype=np.uint8)
    bgra = np.zeros((32, 32, 4), dtype=np.uint8)
    gray = np.zeros((32, 32), dtype=np.uint8)

    assert to_grayscale(bgr).shape == (32, 32)
    assert to_grayscale(bgra).shape == (32, 32)
    assert to_grayscale(gray).shape == (32, 32)

    with pytest.raises(ValueError):
        to_grayscale(np.array([], dtype=np.uint8))


def test_shadow_removal_and_binarization_modes():
    h, w = 200, 300
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Strong diagonal lighting shadow across white paper
    paper = 240.0 - 110.0 * (xx / w) - 40.0 * (yy / h)
    img = np.clip(paper, 0, 255).astype(np.uint8)
    cv2.putText(img, "A7", (70, 125), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 25, 6)

    norm = remove_uneven_illumination(img, kernel_size=41)
    assert float(np.std(norm[:, :40])) < float(np.std(img[:, :40])) + 10.0

    for method in ("adaptive", "otsu", "sauvola"):
        binary = binarize_image(norm, method=method)
        assert binary.dtype == np.uint8
        assert set(np.unique(binary)).issubset({0, 255})
        fg_ratio = float(np.mean(binary > 0))
        assert 0.01 < fg_ratio < 0.35


def test_denoise_and_speck_cleanup():
    img = np.full((120, 200), 245, dtype=np.uint8)
    cv2.putText(img, "5", (75, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 20, 5)
    # Inject isolated 1px salt-and-pepper specks
    img[10, 10] = 0
    img[15, 180] = 0

    for method in ("bilateral", "median", "nlm", "gaussian", "none"):
        denoised = denoise_image(img, method=method, strength=3)
        assert denoised.shape == img.shape

    binary = binarize_image(img, method="otsu")
    cleaned = clean_binary_noise(binary, min_area=12)
    assert cleaned[10, 10] == 0
    assert cleaned[15, 180] == 0
    assert np.count_nonzero(cleaned) > 50


def test_deskew_correction_reduces_tilt():
    canvas = np.full((260, 520), 255, dtype=np.uint8)
    cv2.putText(canvas, "HELLO 2026", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 15, 5)

    mat = cv2.getRotationMatrix2D((260, 130), 6.0, 1.0)
    tilted = cv2.warpAffine(canvas, mat, (520, 260), borderValue=255)

    res = preprocess_document(tilted, PreprocessingConfig(deskew=True, binarize_method="otsu"))
    assert abs(res.skew_angle) >= 3.0
    assert res.deskewed_binary.shape == tilted.shape


def test_extract_paper_page_crops_clutter_and_suppresses_bleed_through():
    # Build synthetic scene: dark/blue patterned border surrounding white sheet
    scene = np.full((720, 620, 3), (120, 45, 25), dtype=np.uint8)
    scene[70:660, 95:555] = (238, 238, 240)
    # Dark sharp foreground writing + faint bleed-through writing
    cv2.putText(scene, "GRAPH", (150, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (30, 35, 50), 4)
    cv2.putText(scene, "BLEED", (150, 460), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (218, 218, 220), 4)

    cropped, did_crop = extract_paper_page(scene)
    assert did_crop is True
    assert cropped.shape[0] < scene.shape[0] and cropped.shape[1] < scene.shape[1]

    prep = preprocess_document(scene)
    assert prep.page_cropped is True
    assert prep.clean_scan is not None
    # Strong foreground ink kept while faint bleed-through near bottom stays suppressed
    top_ink = np.count_nonzero(prep.deskewed_binary[: int(prep.deskewed_binary.shape[0] * 0.45), :])
    bot_ink = np.count_nonzero(prep.deskewed_binary[int(prep.deskewed_binary.shape[0] * 0.55) :, :])
    assert top_ink > 250
    assert bot_ink == 0

    # Clean white form frame without tablecloth must remain uncropped
    clean_page = np.full((400, 400, 3), 250, dtype=np.uint8)
    cv2.rectangle(clean_page, (40, 40), (360, 360), (20, 20, 20), 2)
    _, clean_did = extract_paper_page(clean_page)
    assert clean_did is False
