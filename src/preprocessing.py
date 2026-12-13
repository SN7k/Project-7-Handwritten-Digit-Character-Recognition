"""Image preprocessing pipeline for scanned handwritten documents.

Provides grayscale conversion, uneven illumination normalization, noise removal,
Sauvola/Adaptive/Otsu binarization, projection-profile deskewing, and cleanup.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.config import PreprocessingConfig


@dataclass
class PreprocessingResult:
    """Container holding intermediate and final artifacts from preprocessing."""

    original: np.ndarray
    grayscale: np.ndarray
    illumination_corrected: np.ndarray
    denoised: np.ndarray
    binary_raw: np.ndarray
    binary_clean: np.ndarray
    deskewed_gray: np.ndarray
    deskewed_binary: np.ndarray
    skew_angle: float
    page_cropped: bool = False
    clean_scan: Optional[np.ndarray] = None


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an input BGR/RGB/BGRA/grayscale image to single-channel uint8 grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def remove_uneven_illumination(gray: np.ndarray, kernel_size: int = 51) -> np.ndarray:
    """Normalize shadows and uneven lighting using morphological background estimation."""
    k = max(15, int(kernel_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), sigmaX=max(3.0, k / 6.0))
    background = np.maximum(background, 1).astype(np.float32)

    normalized = (gray.astype(np.float32) / background) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def denoise_image(
    gray: np.ndarray,
    method: str = "bilateral",
    strength: int = 5,
) -> np.ndarray:
    """Apply edge-preserving or salt-and-pepper noise removal to a grayscale image."""
    method = method.lower()
    if method == "none" or strength <= 0:
        return gray.copy()

    odd_k = max(3, int(strength) | 1)
    if method == "median":
        return cv2.medianBlur(gray, odd_k)
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (odd_k, odd_k), 0)
    if method == "bilateral":
        d = max(5, min(15, odd_k + 2))
        sigma = float(max(20, strength * 10))
        return cv2.bilateralFilter(gray, d=d, sigmaColor=sigma, sigmaSpace=sigma)
    if method == "nlm":
        h = float(max(3, strength * 2))
        return cv2.fastNlMeansDenoising(gray, None, h=h, templateWindowSize=7, searchWindowSize=21)

    raise ValueError(f"Unknown denoise method: {method!r}")


def _sauvola_threshold(gray: np.ndarray, window_size: int = 25, k: float = 0.2) -> np.ndarray:
    """Compute Sauvola adaptive threshold returning white foreground (255) on black (0)."""
    win = max(5, int(window_size) | 1)
    gray_f = gray.astype(np.float64)
    mean = cv2.boxFilter(gray_f, ddepth=-1, ksize=(win, win), borderType=cv2.BORDER_REPLICATE)
    sq_mean = cv2.boxFilter(
        gray_f * gray_f, ddepth=-1, ksize=(win, win), borderType=cv2.BORDER_REPLICATE
    )
    variance = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(variance)

    thresh = mean * (1.0 + k * ((std / 128.0) - 1.0))
    binary = np.where(gray_f < thresh, 255, 0).astype(np.uint8)
    return binary


def binarize_image(
    gray: np.ndarray,
    method: str = "adaptive",
    block_size: int = 25,
    adaptive_c: int = 12,
    sauvola_window: int = 25,
    sauvola_k: float = 0.2,
) -> np.ndarray:
    """Binarize grayscale image into white foreground (255) on black background (0)."""
    method = method.lower()
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif method == "adaptive":
        bs = max(3, int(block_size) | 1)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            bs,
            int(adaptive_c),
        )
    elif method == "sauvola":
        binary = _sauvola_threshold(gray, window_size=sauvola_window, k=sauvola_k)
    else:
        raise ValueError(f"Unknown binarize method: {method!r}")

    # Guarantee ink is foreground (minority class) rather than inverted solid white.
    if np.mean(binary > 0) > 0.65:
        binary = cv2.bitwise_not(binary)
    return binary


def extract_colored_ink(
    image: np.ndarray,
    chroma_threshold: int = 26,
    max_gray: int = 218,
) -> Optional[np.ndarray]:
    """Isolate colored pen ink (such as blue ballpoint) robustly across shadows and noise."""
    if image is None or image.ndim != 3 or image.shape[2] < 3:
        return None

    gray = to_grayscale(image)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=8.5)
    bg = np.maximum(bg, 1).astype(np.float32)[:, :, None]

    bgr_norm = np.clip((image[:, :, :3].astype(np.float32) / bg) * 255.0, 0, 255).astype(np.uint8)
    bgr_smooth = cv2.medianBlur(bgr_norm, 3)

    bgr_i = bgr_smooth.astype(np.int16)
    chroma = np.max(bgr_i, axis=2) - np.min(bgr_i, axis=2)
    gray_norm = cv2.cvtColor(bgr_smooth, cv2.COLOR_BGR2GRAY)

    dark_pixels = chroma[gray_norm < max_gray]
    if dark_pixels.size == 0 or float(np.percentile(dark_pixels, 99.0)) < chroma_threshold:
        return None

    mask = np.where((chroma >= chroma_threshold) & (gray_norm < max_gray), 255, 0).astype(np.uint8)
    fg_ratio = float(np.mean(mask > 0))
    if fg_ratio <= 0.001 or fg_ratio >= 0.30:
        return None
    return clean_binary_noise(mask, min_area=12)


def clean_binary_noise(binary: np.ndarray, min_area: int = 10) -> np.ndarray:
    """Remove isolated scanner specks using connected-component area filtering."""
    if min_area <= 1:
        return binary.copy()

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary.copy()

    areas = stats[:, cv2.CC_STAT_AREA]
    keep_mask = areas >= min_area
    keep_mask[0] = False
    cleaned = np.where(keep_mask[labels], 255, 0).astype(np.uint8)
    return cleaned


def _rotate_image(image: np.ndarray, angle_deg: float, border_value: int) -> np.ndarray:
    """Rotate image around its center preserving full bounds where practical."""
    if abs(angle_deg) < 1e-3:
        return image.copy()

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    interp = cv2.INTER_NEAREST if image.ndim == 2 and border_value == 0 else cv2.INTER_LINEAR
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def estimate_skew_angle(binary: np.ndarray, max_angle: float = 12.0) -> float:
    """Estimate document tilt angle (degrees) by maximizing horizontal projection variance."""
    if np.count_nonzero(binary) < 50:
        return 0.0

    # Downscale large images so projection search stays sub-20ms on CPU.
    h, w = binary.shape[:2]
    scale = min(1.0, 500.0 / max(h, w))
    if scale < 1.0:
        small = cv2.resize(binary, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = binary

    best_angle = 0.0
    best_score = -1.0

    # Coarse search at 1.0 degree increments, then fine search at 0.25 degree increments.
    for angle in np.arange(-max_angle, max_angle + 0.01, 1.0):
        rotated = _rotate_image(small, float(angle), border_value=0)
        proj = np.sum(rotated > 0, axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    fine_start = max(-max_angle, best_angle - 1.0)
    fine_end = min(max_angle, best_angle + 1.0)
    for angle in np.arange(fine_start, fine_end + 0.01, 0.25):
        rotated = _rotate_image(small, float(angle), border_value=0)
        proj = np.sum(rotated > 0, axis=1, dtype=np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return round(best_angle, 2)


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points consistently as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()
    return np.array(
        [
            pts[int(np.argmin(sums))],
            pts[int(np.argmin(diffs))],
            pts[int(np.argmax(sums))],
            pts[int(np.argmax(diffs))],
        ],
        dtype=np.float32,
    )


def _quad_has_valid_angles(ordered: np.ndarray, min_deg: float = 65.0, max_deg: float = 115.0) -> bool:
    """Check that all 4 interior corner angles look rectangular (avoid extreme skew warps)."""
    for idx in range(4):
        p_prev = ordered[(idx - 1) % 4]
        p_curr = ordered[idx]
        p_next = ordered[(idx + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-3:
            return False
        cos_a = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        deg = float(np.degrees(np.arccos(cos_a)))
        if not (min_deg <= deg <= max_deg):
            return False
    return True


def _trim_dark_outer_bands(cropped: np.ndarray) -> np.ndarray:
    """Trim dark spine seams, spiral margins, or slanted background slats along page edges."""
    ch, cw = cropped.shape[:2]
    if ch < 200 or cw < 200:
        return cropped

    c_gray = to_grayscale(cropped)
    if cropped.ndim == 3:
        hsv = cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV)
        c_chroma = hsv[:, :, 1]
    else:
        c_chroma = np.zeros_like(c_gray)

    # Identify genuine non-paper columns/rows (dark OR saturated colorful tablecloth/binding)
    non_paper = (c_gray < 132) | (c_chroma > 38)

    col_bad = np.mean(non_paper, axis=0)
    left_lim = max(8, int(cw * 0.14))
    left_seams = np.where(col_bad[2:left_lim] > 0.35)[0]
    trim_l = (2 + int(left_seams[-1]) + 8) if left_seams.size > 0 else max(4, int(cw * 0.012))

    right_start = min(cw - 8, int(cw * 0.86))
    right_seams = np.where(col_bad[right_start : cw - 2] > 0.35)[0]
    trim_r = (right_start + int(right_seams[0]) - 8) if right_seams.size > 0 else (cw - max(4, int(cw * 0.012)))

    row_bad = np.mean(non_paper, axis=1)
    top_lim = max(8, int(ch * 0.07))
    top_seams = np.where(row_bad[2:top_lim] > 0.30)[0]
    trim_t = (2 + int(top_seams[-1]) + 6) if top_seams.size > 0 else max(4, int(ch * 0.012))

    bot_start = min(ch - 8, int(ch * 0.93))
    bot_seams = np.where(row_bad[bot_start : ch - 2] > 0.30)[0]
    trim_b = (bot_start + int(bot_seams[0]) - 6) if bot_seams.size > 0 else (ch - max(4, int(ch * 0.012)))

    if (trim_r - trim_l) >= cw * 0.68 and (trim_b - trim_t) >= ch * 0.72:
        return cropped[trim_t:trim_b, trim_l:trim_r]
    return cropped


def extract_paper_page(image: np.ndarray) -> Tuple[np.ndarray, bool]:
    """CamScanner-style foreground paper detection and clutter/watermark cropping."""
    if image is None or image.ndim != 3 or image.shape[2] < 3:
        return (image.copy() if image is not None else image), False

    h, w = image.shape[:2]
    if min(h, w) < 220:
        return image.copy(), False

    scale = min(1.0, 640.0 / float(max(h, w)))
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    small = cv2.resize(image[:, :, :3], (sw, sh), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    chroma = np.sqrt((a.astype(np.float32) - 128.0) ** 2 + (b.astype(np.float32) - 128.0) ** 2)

    l_ref = max(128.0, float(np.percentile(L, 65)) - 36.0)
    paper_raw = np.where((L >= l_ref) & (chroma <= 22.0), 255, 0).astype(np.uint8)

    # Check if outer perimeter already is uniform clean paper (preserve full-frame forms & fiducials)
    rim = max(4, int(min(sw, sh) * 0.03))
    ring_mask = np.zeros((sh, sw), dtype=bool)
    ring_mask[:rim, :] = True
    ring_mask[sh - rim :, :] = True
    ring_mask[:, :rim] = True
    ring_mask[:, sw - rim :] = True
    outer_paper_ratio = float(np.mean(paper_raw[ring_mask] > 0))
    if outer_paper_ratio >= 0.84:
        return image.copy(), False

    # Close dark ink inside paper and gently open thin outer margin bridges
    paper = cv2.morphologyEx(paper_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=8)
    best_idx = -1
    best_area = 0.0
    for idx in range(1, num):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_idx = idx

    if best_idx == -1:
        return image.copy(), False

    area_ratio = best_area / float(sw * sh)
    if area_ratio < 0.30 or area_ratio > 0.94:
        return image.copy(), False

    comp = np.where(labels == best_idx, 255, 0).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return image.copy(), False
    cnt = max(cnts, key=cv2.contourArea)

    bx = int(stats[best_idx, cv2.CC_STAT_LEFT])
    by = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])

    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
    use_warp = False
    src_pts: Optional[np.ndarray] = None

    if len(approx) == 4 and cv2.isContourConvex(approx):
        cand = _order_quad(approx.astype(np.float32) / scale)
        if _quad_has_valid_angles(cand):
            src_pts = cand
            use_warp = True
    else:
        rect = cv2.minAreaRect(cnt)
        rect_w, rect_h = rect[1]
        rect_area = max(1.0, float(rect_w * rect_h))
        angle = abs(float(rect[2]))
        near_axis = (angle <= 15.0) or (abs(angle - 90.0) <= 15.0)
        if near_axis and (best_area / rect_area) >= 0.78:
            src_pts = _order_quad(cv2.boxPoints(rect).astype(np.float32) / scale)
            use_warp = True

    if use_warp and src_pts is not None:
        out_w = int(max(np.linalg.norm(src_pts[1] - src_pts[0]), np.linalg.norm(src_pts[2] - src_pts[3])))
        out_h = int(max(np.linalg.norm(src_pts[3] - src_pts[0]), np.linalg.norm(src_pts[2] - src_pts[1])))
        if out_w < 120 or out_h < 120:
            return image.copy(), False
        dst_pts = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        cropped = cv2.warpPerspective(
            image[:, :, :3],
            matrix,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        x1 = max(0, int(round(bx / scale)))
        y1 = max(0, int(round(by / scale)))
        x2 = min(w, int(round((bx + bw) / scale)))
        y2 = min(h, int(round((by + bh) / scale)))
        if (x2 - x1) < 120 or (y2 - y1) < 120:
            return image.copy(), False
        cropped = image[y1:y2, x1:x2, :3].copy()

    cropped = _trim_dark_outer_bands(cropped)
    return cropped, True


def clean_notes_ink(
    gray_or_norm: np.ndarray,
    suppress_bleed_through: bool = True,
    min_area: int = 10,
) -> np.ndarray:
    """Suppress faint back-page ink bleed-through while keeping sharp foreground pen strokes."""
    gray = to_grayscale(gray_or_norm)
    h, w = gray.shape[:2]
    win = max(21, (min(h, w) // 25) | 1)
    win = min(win, 45)
    local_bg = cv2.GaussianBlur(gray, (win, win), 0).astype(np.float32)
    delta = local_bg - gray.astype(np.float32)

    if suppress_bleed_through:
        # Hysteresis: dark foreground ink strokes exceed strong_thresh; bleed-through sits below it
        strong = delta >= 32.0
        weak = (delta >= 16.0).astype(np.uint8) * 255
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
        if n_lbl <= 1:
            return np.zeros_like(gray)

        keep = np.zeros(n_lbl, dtype=bool)
        strong_ids = np.unique(lbls[strong])
        for sid in strong_ids:
            if sid == 0:
                continue
            area = int(stats[sid, cv2.CC_STAT_AREA])
            if area >= max(6, min_area):
                keep[sid] = True
            elif area >= 4:
                # Keep tiny high-contrast punctuation / i-dots
                comp_max_delta = float(np.max(delta[lbls == sid]))
                if comp_max_delta >= 52.0:
                    keep[sid] = True
        mask = np.where(keep[lbls], 255, 0).astype(np.uint8)
    else:
        mask = np.where(delta >= 18.0, 255, 0).astype(np.uint8)
        mask = clean_binary_noise(mask, min_area=min_area)

    if np.mean(mask > 0) > 0.65:
        mask = cv2.bitwise_not(mask)
    return mask


def build_clean_scan_image(
    normalized_gray: np.ndarray,
    ink_mask: np.ndarray,
) -> np.ndarray:
    """Render a crisp CamScanner-style pure-white scan PNG preserving natural charcoal ink strokes."""
    clean = np.full_like(normalized_gray, 255)
    stroke_zone = cv2.dilate(ink_mask, np.ones((2, 2), np.uint8), iterations=1) > 0
    stretched = np.clip((normalized_gray.astype(np.float32) - 85.0) * (255.0 / 140.0), 12, 255).astype(np.uint8)
    clean[stroke_zone] = np.minimum(clean[stroke_zone], stretched[stroke_zone])
    return clean


def preprocess_document(
    image: np.ndarray,
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessingResult:
    """Run the full preprocessing pipeline from raw scan to cleaned & deskewed binary image."""
    cfg = config or PreprocessingConfig()
    cropped, page_cropped = extract_paper_page(image) if cfg.auto_crop_page else (image.copy(), False)
    original = cropped
    gray = to_grayscale(cropped)

    illumination_corrected = (
        remove_uneven_illumination(gray, kernel_size=cfg.shadow_kernel_size)
        if cfg.remove_shadows
        else gray.copy()
    )
    denoised = denoise_image(
        illumination_corrected,
        method=cfg.denoise_method,
        strength=cfg.denoise_strength,
    )

    if page_cropped and cfg.suppress_bleed_through:
        binary_clean = clean_notes_ink(
            illumination_corrected,
            suppress_bleed_through=True,
            min_area=cfg.min_noise_area,
        )
        binary_raw = binary_clean.copy()
    else:
        binary_raw = binarize_image(
            denoised,
            method=cfg.binarize_method,
            block_size=cfg.adaptive_block_size,
            adaptive_c=cfg.adaptive_c,
            sauvola_window=cfg.sauvola_window,
            sauvola_k=cfg.sauvola_k,
        )
        binary_clean = (
            clean_binary_noise(binary_raw, min_area=cfg.min_noise_area)
            if cfg.morph_cleanup
            else binary_raw.copy()
        )

    skew_angle = 0.0
    if cfg.deskew:
        skew_angle = estimate_skew_angle(binary_clean, max_angle=cfg.max_skew_angle)

    if abs(skew_angle) >= 0.25:
        deskewed_gray = _rotate_image(illumination_corrected, skew_angle, border_value=255)
        deskewed_binary = _rotate_image(binary_clean, skew_angle, border_value=0)
        _, deskewed_binary = cv2.threshold(deskewed_binary, 127, 255, cv2.THRESH_BINARY)
    else:
        deskewed_gray = illumination_corrected.copy()
        deskewed_binary = binary_clean.copy()

    clean_scan = build_clean_scan_image(deskewed_gray, deskewed_binary)

    return PreprocessingResult(
        original=original,
        grayscale=gray,
        illumination_corrected=illumination_corrected,
        denoised=denoised,
        binary_raw=binary_raw,
        binary_clean=binary_clean,
        deskewed_gray=deskewed_gray,
        deskewed_binary=deskewed_binary,
        skew_angle=skew_angle,
        page_cropped=page_cropped,
        clean_scan=clean_scan,
    )
