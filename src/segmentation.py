"""Document alignment, line/character segmentation, and 28x28 patch normalization."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage

from src.config import SegmentationConfig


@dataclass
class AlignedForm:
    """Result of fiducial-based or border-based perspective alignment."""

    binary: np.ndarray
    gray: np.ndarray
    aligned: bool
    detected_corners: Optional[Dict[str, Tuple[float, float]]] = None
    color: Optional[np.ndarray] = None


@dataclass
class SegmentedCharacter:
    """Single segmented character bounding box and normalized 28x28 tensor-ready patch."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in ROI coordinates
    global_bbox: Tuple[int, int, int, int]  # (x, y, w, h) in full aligned form coordinates
    patch: np.ndarray  # 28x28 uint8 white-on-black
    line_index: int
    space_before: bool = False


def _find_corner_fiducial(
    gray: np.ndarray,
    x_range: Tuple[int, int],
    y_range: Tuple[int, int],
    expected_area: float,
) -> Optional[Tuple[float, float]]:
    """Locate the dark square fiducial marker inside a grayscale corner quadrant."""
    x1, x2 = x_range
    y1, y2 = y_range
    roi_gray = gray[y1:y2, x1:x2]
    if roi_gray.size == 0:
        return None

    # Local Otsu preserves solid dark squares without the hollowing caused by adaptive thresholds.
    blurred = cv2.GaussianBlur(roi_gray, (3, 3), 0)
    _, roi_bin = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(roi_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = -1.0
    best_center: Optional[Tuple[float, float]] = None

    min_area = max(80.0, expected_area * 0.25)
    max_area = max(min_area * 4.0, expected_area * 3.2)

    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw <= 0 or bh <= 0:
            continue
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue

        aspect = min(bw, bh) / float(max(bw, bh))
        fill_ratio = area / float(bw * bh)
        if aspect < 0.68 or fill_ratio < 0.72:
            continue

        # Confirm the interior is genuinely dark ink, not a bright border triangle.
        patch_gray = roi_gray[by : by + bh, bx : bx + bw]
        mean_intensity = float(np.mean(patch_gray))
        if mean_intensity > 115.0:
            continue

        size_ratio = min(area, expected_area) / max(area, expected_area)
        darkness_bonus = 1.0 - (mean_intensity / 255.0)
        score = aspect * fill_ratio * (0.4 + 0.4 * size_ratio + 0.2 * darkness_bonus)
        if score > best_score:
            best_score = score
            moments = cv2.moments(cnt)
            if moments["m00"] > 0:
                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]
            else:
                cx = bx + bw / 2.0
                cy = by + bh / 2.0
            best_center = (float(x1 + cx), float(y1 + cy))

    return best_center


def align_form_by_fiducials(
    binary: np.ndarray,
    gray: np.ndarray,
    template: Dict,
) -> AlignedForm:
    """Perspective-warp a scanned form using the 4 corner fiducial markers."""
    fiducials = template.get("fiducials", {})
    if not fiducials.get("enabled", False):
        return AlignedForm(binary=binary, gray=gray, aligned=False)

    target_w = int(template["canvas_width"])
    target_h = int(template["canvas_height"])
    h, w = binary.shape[:2]

    marker_size = float(fiducials.get("marker_size", 46))
    scale_x = w / float(target_w)
    scale_y = h / float(target_h)
    expected_area = (marker_size * scale_x) * (marker_size * scale_y)

    qx = max(40, int(w * 0.25))
    qy = max(40, int(h * 0.25))

    quadrants = {
        "top_left": ((0, qx), (0, qy)),
        "top_right": ((w - qx, w), (0, qy)),
        "bottom_right": ((w - qx, w), (h - qy, h)),
        "bottom_left": ((0, qx), (h - qy, h)),
    }

    detected: Dict[str, Tuple[float, float]] = {}
    for key, (xr, yr) in quadrants.items():
        center = _find_corner_fiducial(gray, xr, yr, expected_area)
        if center is None:
            return AlignedForm(binary=binary, gray=gray, aligned=False)
        detected[key] = center

    dst_centers = fiducials["centers"]
    order = ("top_left", "top_right", "bottom_right", "bottom_left")
    src_pts = np.array([detected[k] for k in order], dtype=np.float32)
    dst_pts = np.array([dst_centers[k] for k in order], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_gray = cv2.warpPerspective(
        gray,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    warped_bin = cv2.warpPerspective(
        binary,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    _, warped_bin = cv2.threshold(warped_bin, 127, 255, cv2.THRESH_BINARY)
    return AlignedForm(
        binary=warped_bin,
        gray=warped_gray,
        aligned=True,
        detected_corners=detected,
    )


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as (top_left, top_right, bottom_right, bottom_left)."""
    pts = pts.reshape(4, 2).astype(np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()
    tl = pts[int(np.argmin(sums))]
    br = pts[int(np.argmax(sums))]
    tr = pts[int(np.argmin(diffs))]
    bl = pts[int(np.argmax(diffs))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def align_form_by_border(
    binary: np.ndarray,
    gray: np.ndarray,
    template: Dict,
    color: Optional[np.ndarray] = None,
) -> AlignedForm:
    """Perspective-warp a bordered form using its outer rectangular frame."""
    border_box = template.get("border_box")
    if not border_box or len(border_box) != 4:
        return AlignedForm(binary=binary, gray=gray, aligned=False, color=color)

    h, w = gray.shape[:2]
    total_area = float(h * w)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return AlignedForm(binary=binary, gray=gray, aligned=False, color=color)

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    if area < total_area * 0.40:
        return AlignedForm(binary=binary, gray=gray, aligned=False, color=color)

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
    if len(approx) == 4:
        src_pts = _order_quad_points(approx)
    else:
        rect = cv2.minAreaRect(largest)
        src_pts = _order_quad_points(cv2.boxPoints(rect))

    bx1, by1, bx2, by2 = [float(v) for v in border_box]
    dst_aspect = (bx2 - bx1) / max(1.0, (by2 - by1))
    src_w = float(np.linalg.norm(src_pts[1] - src_pts[0]))
    src_h = float(np.linalg.norm(src_pts[3] - src_pts[0]))
    src_aspect = src_w / max(1.0, src_h)
    if not (0.72 <= (src_aspect / dst_aspect) <= 1.38):
        return AlignedForm(binary=binary, gray=gray, aligned=False, color=color)

    target_w = int(template["canvas_width"])
    target_h = int(template["canvas_height"])
    dst_pts = np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], dtype=np.float32)

    # Skip perspective resampling when the image is already aligned within a few pixels.
    max_delta = float(np.max(np.abs(src_pts - dst_pts)))
    if gray.shape[:2] == (target_h, target_w) and max_delta <= 5.0:
        return AlignedForm(
            binary=binary,
            gray=gray,
            aligned=True,
            color=color,
        )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_gray = cv2.warpPerspective(
        gray,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    warped_bin = cv2.warpPerspective(
        binary,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    _, warped_bin = cv2.threshold(warped_bin, 127, 255, cv2.THRESH_BINARY)

    warped_color = None
    if color is not None and color.ndim == 3:
        warped_color = cv2.warpPerspective(
            color,
            matrix,
            (target_w, target_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    return AlignedForm(
        binary=warped_bin,
        gray=warped_gray,
        aligned=True,
        color=warped_color,
    )


def strip_box_borders(roi_binary: np.ndarray) -> np.ndarray:
    """Remove stray horizontal or vertical box borders along ROI margins without erasing ink."""
    h, w = roi_binary.shape[:2]
    if h < 12 or w < 12:
        return roi_binary.copy()

    cleaned = roi_binary.copy()

    h_len = max(35, int(w * 0.48))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    h_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, h_kernel)
    # Only erase horizontal lines that live near the top or bottom border margin.
    margin_y = max(4, int(h * 0.14))
    h_mask = np.zeros_like(h_lines)
    h_mask[:margin_y, :] = h_lines[:margin_y, :]
    h_mask[h - margin_y :, :] = h_lines[h - margin_y :, :]
    cleaned = cv2.subtract(cleaned, cv2.dilate(h_mask, np.ones((3, 1), np.uint8)))

    v_len = max(30, int(h * 0.60))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    v_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, v_kernel)
    margin_x = max(4, int(w * 0.08))
    v_mask = np.zeros_like(v_lines)
    v_mask[:, :margin_x] = v_lines[:, :margin_x]
    v_mask[:, w - margin_x :] = v_lines[:, w - margin_x :]
    cleaned = cv2.subtract(cleaned, cv2.dilate(v_mask, np.ones((1, 3), np.uint8)))

    return cleaned


def remove_ruled_lines(binary: np.ndarray) -> np.ndarray:
    """Suppress long thin horizontal ruled lines, dashed rules, and vertical notebook margin lines."""
    h, w = binary.shape[:2]
    if h < 80 or w < 120 or np.count_nonzero(binary) == 0:
        return binary.copy()

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary.copy()

    keep = np.ones(num_labels, dtype=bool)
    keep[0] = False
    for idx in range(1, num_labels):
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        is_horiz_rule = cw > w * 0.25 and ch < max(16, int(h * 0.025)) and (cw / max(1, ch)) > 11.0
        is_thin_curved_rule = False
        if not is_horiz_rule and cw > max(90, int(w * 0.16)) and ch < max(22, int(h * 0.025)):
            comp = labels == idx
            col_cov = float(np.mean(np.any(comp, axis=0)))
            mean_thickness = area / max(1.0, float(cw) * col_cov)
            if mean_thickness <= 6.0:
                is_thin_curved_rule = True
        is_vert_margin = ch > h * 0.22 and cw < max(18, int(w * 0.04)) and (ch / max(1, cw)) > 10.0
        if is_horiz_rule or is_thin_curved_rule or is_vert_margin:
            keep[idx] = False

    return np.where(keep[labels], 255, 0).astype(np.uint8)


def segment_lines(
    binary: np.ndarray,
    min_line_height: int = 10,
    pad: int = 2,
) -> List[Tuple[int, int]]:
    """Split a binary image into upright text lines, splitting descending-stroke merges via projection valleys."""
    h, _ = binary.shape[:2]
    if h == 0 or np.count_nonzero(binary) == 0:
        return []

    row_sums = np.sum(binary > 0, axis=1).astype(np.float32)
    k5 = np.ones(5, dtype=np.float32) / 5.0
    smooth = np.convolve(row_sums, k5, mode="same")
    peak_global = float(np.max(smooth))
    if peak_global <= 0.0:
        return []

    bg_p15 = float(np.percentile(smooth, 15))
    coarse_thresh = (
        max(0.5, min(peak_global * 0.06, max(1.0, bg_p15 * 1.4))) if bg_p15 > 0.0 else 0.5
    )
    active = smooth > coarse_thresh

    blocks: List[Tuple[int, int]] = []
    in_block = False
    start = 0
    for y in range(h):
        if active[y] and not in_block:
            start = y
            in_block = True
        elif not active[y] and in_block:
            if y - start >= min_line_height:
                blocks.append((start, y))
            in_block = False
    if in_block and (h - start >= min_line_height):
        blocks.append((start, h))

    if not blocks:
        return []

    k9 = np.ones(9, dtype=np.float32) / 9.0
    sm9 = np.convolve(row_sums, k9, mode="same")
    sm_max = float(np.max(sm9))

    lines: List[Tuple[int, int]] = []
    for by1, by2 in blocks:
        bh = by2 - by1
        sub_prof = sm9[by1:by2]
        local_max = float(np.max(sub_prof))
        if bh <= max(32, min_line_height * 3) and float(np.min(sub_prof)) > local_max * 0.15:
            lines.append((max(0, by1 - pad), min(h, by2 + pad)))
            continue

        min_peak_h = max(local_max * 0.22, sm_max * 0.15)
        peaks: List[int] = []
        radius = max(12, min_line_height + 4)
        for idx in range(len(sub_prof)):
            val = float(sub_prof[idx])
            if val < min_peak_h:
                continue
            lo = max(0, idx - radius)
            hi = min(len(sub_prof), idx + radius + 1)
            if val >= float(np.max(sub_prof[lo:hi])) - 1e-4:
                if not peaks or (idx - peaks[-1]) >= radius:
                    peaks.append(idx)

        if len(peaks) <= 1:
            lines.append((max(0, by1 - pad), min(h, by2 + pad)))
            continue

        cuts = [0]
        for p1, p2 in zip(peaks[:-1], peaks[1:]):
            span = p2 - p1
            mid1 = p1 + max(4, span // 5)
            mid2 = p2 - max(4, span // 5)
            if mid2 <= mid1:
                continue
            v_idx = mid1 + int(np.argmin(sub_prof[mid1:mid2]))
            min_pk = min(float(sub_prof[p1]), float(sub_prof[p2]))
            if float(sub_prof[v_idx]) <= min_pk * 0.48:
                cuts.append(v_idx)
        cuts.append(bh)

        for c1, c2 in zip(cuts[:-1], cuts[1:]):
            seg_prof = row_sums[by1 + c1 : by1 + c2]
            nz = np.where(seg_prof > 0)[0]
            if len(nz) == 0:
                continue
            sy1 = by1 + c1 + int(nz[0])
            sy2 = by1 + c1 + int(nz[-1]) + 1
            if (sy2 - sy1) >= min_line_height and float(np.max(seg_prof)) >= 3.0:
                lines.append((max(0, sy1 - pad), min(h, sy2 + pad)))

    return lines


def _merge_broken_vertical_boxes(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Merge small vertical fragments (such as i/j dots) with their companion stem."""
    if len(boxes) <= 1:
        return boxes

    heights = [b[3] for b in boxes]
    median_h = float(np.median(heights))
    used = [False] * len(boxes)
    merged: List[Tuple[int, int, int, int]] = []

    # Sort tallest first so stems absorb nearby small dots cleanly.
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][3], reverse=True)
    for i in order:
        if used[i]:
            continue
        x, y, w, h = boxes[i]
        x2, y2 = x + w, y + h
        cx = x + w / 2.0

        for j in order:
            if i == j or used[j]:
                continue
            bx, by, bw, bh = boxes[j]
            bx2, by2 = bx + bw, by + bh
            bcx = bx + bw / 2.0

            if bh > 0.55 * median_h:
                continue

            horiz_overlap = min(x2, bx2) - max(x, bx)
            close_horizontally = horiz_overlap > 0 or abs(cx - bcx) <= max(w, bw) * 0.65
            vert_gap = min(abs(by - y2), abs(y - by2))
            if close_horizontally and vert_gap <= max(8.0, median_h * 0.55):
                x = min(x, bx)
                y = min(y, by)
                x2 = max(x2, bx2)
                y2 = max(y2, by2)
                used[j] = True

        used[i] = True
        merged.append((x, y, x2 - x, y2 - y))

    return merged


def _split_touching_box(
    binary_roi: np.ndarray,
    box: Tuple[int, int, int, int],
    median_w: float,
    median_h: float,
    ratio_thresh: float,
    depth: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """Recursively split wide touching characters at deep vertical projection valleys."""
    x, y, w, h = box
    if depth >= 2 or w < 16 or h < 8:
        return [box]

    ref_w = max(median_w, median_h * 0.48)
    if w <= ref_w * ratio_thresh or w <= h * 0.85:
        return [box]

    patch = binary_roi[y : y + h, x : x + w]
    col_sums = np.sum(patch > 0, axis=0)
    left_lim = max(3, int(w * 0.25))
    right_lim = min(w - 3, int(w * 0.75))
    if right_lim <= left_lim:
        return [box]

    mid_slice = col_sums[left_lim:right_lim]
    min_val = int(np.min(mid_slice))
    # Only split on genuine pinch valleys so wide letters like M or W remain intact.
    if min_val > max(2, int(h * 0.14)):
        return [box]

    split_offset = left_lim + int(np.argmin(mid_slice))
    left_box = (x, y, split_offset, h)
    right_box = (x + split_offset, y, w - split_offset, h)

    results: List[Tuple[int, int, int, int]] = []
    for sub in (left_box, right_box):
        if sub[2] >= 3:
            results.extend(
                _split_touching_box(binary_roi, sub, median_w, median_h, ratio_thresh, depth + 1)
            )
    return results if results else [box]


def _sort_boxes_reading_order(
    boxes: List[Tuple[int, int, int, int]],
    row_overlap_ratio: float = 0.45,
) -> List[Tuple[int, Tuple[int, int, int, int]]]:
    """Cluster boxes into visual lines and return (line_index, box) sorted left-to-right."""
    if not boxes:
        return []

    sorted_by_y = sorted(boxes, key=lambda b: b[1] + b[3] / 2.0)
    rows: List[List[Tuple[int, int, int, int]]] = [[sorted_by_y[0]]]

    for box in sorted_by_y[1:]:
        _, y, _, h = box
        cy = y + h / 2.0
        ref_row = rows[-1]
        row_y1 = min(b[1] for b in ref_row)
        row_y2 = max(b[1] + b[3] for b in ref_row)
        row_h = max(1, row_y2 - row_y1)

        overlap = min(y + h, row_y2) - max(y, row_y1)
        same_line = (overlap / float(min(h, row_h))) >= row_overlap_ratio or (
            row_y1 <= cy <= row_y2
        )
        if same_line:
            ref_row.append(box)
        else:
            rows.append([box])

    ordered: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for line_idx, row in enumerate(rows):
        for box in sorted(row, key=lambda b: b[0]):
            ordered.append((line_idx, box))
    return ordered


def normalize_character_patch(
    patch: np.ndarray,
    inner_size: int = 20,
    canvas_size: int = 28,
) -> np.ndarray:
    """Resize a foreground glyph preserving aspect ratio and center-of-mass on 28x28 canvas."""
    if patch.size == 0 or np.count_nonzero(patch) == 0:
        return np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    coords = np.column_stack(np.where(patch > 0))
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0) + 1
    cropped = patch[y_min:y_max, x_min:x_max].copy()

    h, w = cropped.shape
    # Slightly thicken hairline strokes from high-res scans before downscaling to 20px.
    if max(h, w) >= 44 and np.mean(cropped > 0) < 0.16:
        cropped = cv2.dilate(cropped, np.ones((2, 2), np.uint8), iterations=1)

    scale = inner_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    y_off = (canvas_size - new_h) // 2
    x_off = (canvas_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    # Shift glyph so its intensity center of mass aligns with canvas center (14, 14).
    total_mass = float(np.sum(canvas))
    if total_mass > 0:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_x = int(round((canvas_size / 2.0) - cx))
        shift_y = int(round((canvas_size / 2.0) - cy))
        max_shift = (canvas_size - max(new_w, new_h)) // 2 + 1
        shift_x = int(np.clip(shift_x, -max_shift, max_shift))
        shift_y = int(np.clip(shift_y, -max_shift, max_shift))
        if shift_x != 0 or shift_y != 0:
            matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            canvas = cv2.warpAffine(
                canvas,
                matrix,
                (canvas_size, canvas_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

    return canvas


def segment_characters(
    binary_roi: np.ndarray,
    config: Optional[SegmentationConfig] = None,
    origin_offset: Tuple[int, int] = (0, 0),
) -> List[SegmentedCharacter]:
    """Segment individual characters from a binary ROI and normalize each into 28x28."""
    cfg = config or SegmentationConfig()
    if binary_roi.size == 0 or np.count_nonzero(binary_roi) == 0:
        return []

    work = strip_box_borders(binary_roi) if cfg.strip_box_borders else binary_roi.copy()
    roi_h, roi_w = work.shape[:2]
    roi_area = float(roi_h * roi_w)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    raw_boxes: List[Tuple[int, int, int, int]] = []

    for idx in range(1, num_labels):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])

        if area < cfg.min_char_area or h < cfg.min_char_height or w < cfg.min_char_width:
            continue
        if area > roi_area * cfg.max_char_area_ratio:
            continue
        # Reject full-width horizontal divider bars that escaped border stripping.
        if w > roi_w * 0.80 and h < max(6, int(roi_h * 0.12)):
            continue

        raw_boxes.append((x, y, w, h))

    if not raw_boxes:
        return []

    if cfg.merge_broken_vertical:
        raw_boxes = _merge_broken_vertical_boxes(raw_boxes)

    if cfg.split_touching_chars and len(raw_boxes) >= 1:
        median_w = float(np.median([b[2] for b in raw_boxes]))
        median_h = float(np.median([b[3] for b in raw_boxes]))
        split_boxes: List[Tuple[int, int, int, int]] = []
        for box in raw_boxes:
            split_boxes.extend(
                _split_touching_box(
                    work,
                    box,
                    median_w=median_w,
                    median_h=median_h,
                    ratio_thresh=cfg.touching_width_ratio,
                )
            )
        raw_boxes = split_boxes

    ordered = _sort_boxes_reading_order(raw_boxes, row_overlap_ratio=cfg.row_overlap_ratio)
    if not ordered:
        return []

    # Estimate typical character width and intra-word gap to detect word spaces cleanly.
    widths = [b[2] for _, b in ordered]
    heights = [b[3] for _, b in ordered]
    typical_w = float(np.median(widths))
    typical_h = float(np.median(heights))

    same_line_gaps: List[int] = []
    for idx in range(1, len(ordered)):
        if ordered[idx][0] == ordered[idx - 1][0]:
            gap_val = ordered[idx][1][0] - (ordered[idx - 1][1][0] + ordered[idx - 1][1][2])
            if gap_val >= 0:
                same_line_gaps.append(gap_val)

    base_thresh = max(typical_w * cfg.word_space_ratio, typical_h * 0.35)
    if len(same_line_gaps) >= 3:
        median_gap = max(2.0, float(np.median(same_line_gaps)))
        space_thresh = max(base_thresh, median_gap * 1.9)
    else:
        space_thresh = base_thresh

    ox, oy = origin_offset
    pad = cfg.pad_margin
    segmented: List[SegmentedCharacter] = []

    prev_line = -1
    prev_x2 = 0
    for line_idx, (x, y, w, h) in ordered:
        space_before = False
        if line_idx == prev_line:
            gap = x - prev_x2
            if gap > space_thresh:
                space_before = True
        elif prev_line != -1:
            space_before = True

        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(roi_w, x + w + pad)
        y2 = min(roi_h, y + h + pad)

        crop = work[y1:y2, x1:x2]
        patch = normalize_character_patch(
            crop,
            inner_size=cfg.inner_size,
            canvas_size=cfg.canvas_size,
        )

        segmented.append(
            SegmentedCharacter(
                bbox=(x, y, w, h),
                global_bbox=(ox + x, oy + y, w, h),
                patch=patch,
                line_index=line_idx,
                space_before=space_before,
            )
        )
        prev_line = line_idx
        prev_x2 = x + w

    return segmented
