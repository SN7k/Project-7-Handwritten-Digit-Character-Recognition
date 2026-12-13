"""Printable blank form generator and realistic noisy synthetic scan generator."""

import json
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import BRAINWARE_TEMPLATE_PATH, DEFAULT_FORM_TEMPLATE_PATH, SAMPLE_FORMS_DIR


def load_form_template(template_path: Path = DEFAULT_FORM_TEMPLATE_PATH) -> Dict:
    """Load a structured form template JSON definition."""
    with open(template_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a crisp TrueType font on Windows/Linux with graceful fallback."""
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_blank_form(
    template_path: Path = DEFAULT_FORM_TEMPLATE_PATH,
    output_path: Optional[Path] = None,
) -> np.ndarray:
    """Render a printable blank form PNG with 4 corner fiducials and labeled field boxes."""
    template = load_form_template(template_path)
    w = int(template["canvas_width"])
    h = int(template["canvas_height"])

    pil_img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(pil_img)

    title_font = _load_font(42, bold=True)
    sub_font = _load_font(22, bold=False)
    label_font = _load_font(24, bold=True)
    hint_font = _load_font(18, bold=False)

    # Header section
    title = template.get("template_name", "HANDWRITTEN FORM").upper()
    draw.text((110, 82), title, fill=(20, 20, 20), font=title_font)
    draw.text(
        (110, 140),
        "Write clearly inside each box in dark ink. Keep the 4 corner squares visible when scanning.",
        fill=(95, 95, 95),
        font=sub_font,
    )
    draw.line([(110, 185), (w - 110, 185)], fill=(40, 40, 40), width=3)

    # 4 corner fiducials for automated perspective alignment
    fid = template.get("fiducials", {})
    if fid.get("enabled", False):
        m_size = int(fid.get("marker_size", 46))
        half = m_size // 2
        for cx, cy in fid["centers"].values():
            draw.rectangle(
                [cx - half, cy - half, cx + half, cy + half],
                fill=(0, 0, 0),
            )

    # Field boxes
    for fld in template["fields"]:
        x1, y1, x2, y2 = fld["box"]
        draw.text((x1, y1 - 38), fld["label"], fill=(25, 25, 25), font=label_font)
        draw.rectangle([x1, y1, x2, y2], outline=(55, 55, 55), width=3)
        hint = fld.get("hint", "")
        if hint:
            draw.text((x1 + 8, y2 + 8), hint, fill=(135, 135, 135), font=hint_font)

    # Footer note
    draw.text(
        (110, h - 90),
        "Project 7 - Automated Handwritten Form Processing Pipeline",
        fill=(120, 120, 120),
        font=hint_font,
    )

    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), bgr)
    return bgr


def _draw_handwritten_char(
    canvas: np.ndarray,
    ch: str,
    origin_x: int,
    baseline_y: int,
    scale: float,
    thickness: int,
    rng: random.Random,
) -> int:
    """Render a slightly perturbed handwritten-style character and return advance width."""
    tmp = np.zeros((130, 110), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX if rng.random() > 0.35 else cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(tmp, ch, (18, 92), font, scale, 255, thickness, lineType=cv2.LINE_AA)

    # Slight slant + angle jitter to mimic natural handwriting variance.
    angle = rng.uniform(-7.0, 7.0)
    shear = rng.uniform(-0.14, 0.14)
    center = (55.0, 65.0)
    rot_m = cv2.getRotationMatrix2D(center, angle, 1.0)
    rot_m[0, 1] += shear
    warped = cv2.warpAffine(tmp, rot_m, (110, 130), flags=cv2.INTER_LINEAR, borderValue=0)

    coords = np.column_stack(np.where(warped > 35))
    if len(coords) == 0:
        return int(24 * scale)

    y1, x1 = coords.min(axis=0)
    y2, x2 = coords.max(axis=0) + 1
    glyph = warped[y1:y2, x1:x2]
    gh, gw = glyph.shape

    y_jitter = rng.randint(-4, 4)
    paste_y = max(0, min(canvas.shape[0] - gh, baseline_y - gh + y_jitter))
    paste_x = max(0, min(canvas.shape[1] - gw, origin_x))

    roi = canvas[paste_y : paste_y + gh, paste_x : paste_x + gw]
    ink_alpha = (glyph.astype(np.float32) / 255.0)[:, :, None]
    ink_color = np.array([rng.randint(12, 40), rng.randint(12, 42), rng.randint(18, 55)], dtype=np.float32)
    blended = roi.astype(np.float32) * (1.0 - ink_alpha) + ink_color * ink_alpha
    canvas[paste_y : paste_y + gh, paste_x : paste_x + gw] = np.clip(blended, 0, 255).astype(np.uint8)

    return gw + rng.randint(8, 13)


def apply_scanner_artifacts(
    image: np.ndarray,
    tilt_deg: float = 0.0,
    shadow_strength: float = 0.0,
    noise_sigma: float = 0.0,
    salt_pepper_prob: float = 0.0,
    blur_ksize: int = 0,
    seed: int = 42,
) -> np.ndarray:
    """Apply realistic tilt, lighting shadow, scanner noise, and blur to a clean form."""
    rng = np.random.default_rng(seed)
    out = image.astype(np.float32)
    h, w = out.shape[:2]

    if shadow_strength > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (xx / max(1, w)) * 0.65 + (yy / max(1, h)) * 0.35
        shade = 1.0 - shadow_strength * (0.25 + 0.75 * grad)
        out *= shade[:, :, None]

    if noise_sigma > 0:
        out += rng.normal(0.0, noise_sigma, size=out.shape).astype(np.float32)

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    if salt_pepper_prob > 0:
        mask = rng.random((h, w))
        out_u8[mask < salt_pepper_prob * 0.5] = 0
        out_u8[mask > 1.0 - salt_pepper_prob * 0.5] = 255

    if blur_ksize >= 3:
        k = int(blur_ksize) | 1
        out_u8 = cv2.GaussianBlur(out_u8, (k, k), 0)

    if abs(tilt_deg) >= 0.2:
        center = (w / 2.0, h / 2.0)
        mat = cv2.getRotationMatrix2D(center, tilt_deg, 0.92)
        out_u8 = cv2.warpAffine(
            out_u8,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(228, 226, 222),
        )

    return out_u8


def _wrap_words_for_box(text: str, max_chars_per_line: int) -> list[str]:
    """Split text into clean word-wrapped lines that fit inside a field box."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= max_chars_per_line:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def generate_synthetic_filled_form(
    field_values: Dict[str, str],
    template_path: Path = DEFAULT_FORM_TEMPLATE_PATH,
    output_path: Optional[Path] = None,
    tilt_deg: float = 0.0,
    shadow_strength: float = 0.0,
    noise_sigma: float = 0.0,
    salt_pepper_prob: float = 0.0,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Populate a blank form with handwritten-style text and optional scanner degradation."""
    rng = random.Random(seed)
    template = load_form_template(template_path)
    canvas = generate_blank_form(template_path=template_path, output_path=None)

    for fld in template["fields"]:
        name = fld["name"]
        raw_value = field_values.get(name, "")
        # Strip punctuation not present in EMNIST (e.g. parentheses or hyphens) cleanly.
        value = "".join(ch for ch in raw_value if ch.isalnum() or ch == " ").strip()
        if not value:
            continue

        x1, y1, x2, y2 = fld["box"]
        inset = int(fld.get("inset", 12)) + 14
        start_x = x1 + inset
        max_x = x2 - inset
        avail_w = max(80, max_x - start_x)
        box_h = y2 - y1

        # Wrap long phrases onto 2 lines when needed so characters stay legible.
        approx_single_line_chars = max(8, int(avail_w / 32.0))
        lines = _wrap_words_for_box(value, approx_single_line_chars) if len(value) > approx_single_line_chars else [value]
        if len(lines) > 2:
            mid = len(value) // 2
            split_at = value.rfind(" ", 0, mid + 6)
            if split_at > 0:
                lines = [value[:split_at].strip(), value[split_at + 1 :].strip()]
            else:
                lines = [value[:mid], value[mid:]]

        longest_line = max(len(line) for line in lines)
        if len(lines) == 1:
            base_scale = min(1.85, max(1.15, box_h / 74.0))
            fit_scale = avail_w / max(1.0, longest_line * 31.0)
            scale = min(base_scale, max(1.02, fit_scale))
            line_baselines = [y2 - inset - 10]
        else:
            fit_scale = avail_w / max(1.0, longest_line * 30.0)
            scale = min(1.32, max(0.95, fit_scale))
            usable_h = max(60, box_h - 2 * inset)
            line_baselines = [
                y1 + inset + int(usable_h * 0.44),
                y1 + inset + int(usable_h * 0.94),
            ]

        thickness = max(3, int(round(scale * 2.1)))

        for line_text, baseline_y in zip(lines, line_baselines):
            cursor_x = start_x
            for ch in line_text:
                if ch == " ":
                    cursor_x += int(24 * scale)
                    continue
                if cursor_x + int(20 * scale) > max_x:
                    break
                advance = _draw_handwritten_char(
                    canvas,
                    ch=ch,
                    origin_x=cursor_x,
                    baseline_y=baseline_y,
                    scale=scale,
                    thickness=thickness,
                    rng=rng,
                )
                cursor_x += advance

    degraded = apply_scanner_artifacts(
        canvas,
        tilt_deg=tilt_deg,
        shadow_strength=shadow_strength,
        noise_sigma=noise_sigma,
        salt_pepper_prob=salt_pepper_prob,
        seed=seed,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), degraded)

    return degraded, field_values


def generate_blank_brainware_form(
    source_path: Path,
    template_path: Path = BRAINWARE_TEMPLATE_PATH,
    output_path: Optional[Path] = None,
) -> np.ndarray:
    """Create a clean blank Brainware cover sheet by erasing colored handwriting inside fields."""
    img = cv2.imread(str(source_path))
    if img is None:
        raise ValueError(f"Could not read source form: {source_path}")

    template = load_form_template(template_path)
    blank = img.copy()
    for fld in template["fields"]:
        x1, y1, x2, y2 = fld["box"]
        roi = blank[y1:y2, x1:x2]
        chroma = np.max(roi.astype(np.int16), axis=2) - np.min(roi.astype(np.int16), axis=2)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mask = (chroma >= 18) & (gray_roi < 225)
        mask_u8 = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1) > 0
        neutral_line = (gray_roi < 185) & (chroma < 32)
        erase = mask_u8 & (~neutral_line)
        roi[erase] = (246, 246, 248)
        blank[y1:y2, x1:x2] = roi

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), blank)
    return blank


def generate_default_samples(
    template_path: Path = DEFAULT_FORM_TEMPLATE_PATH,
    output_dir: Path = SAMPLE_FORMS_DIR,
) -> Dict[str, Path]:
    """Create blank form and 3 realistic test forms (clean, shadowed+tilted, noisy scan)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, Path] = {}

    blank_path = output_dir / "student_form_blank.png"
    brainware_source = SAMPLE_FORMS_DIR / "brainware_exam_cover.png"

    if brainware_source.exists() and BRAINWARE_TEMPLATE_PATH.exists():
        base_img = cv2.imread(str(brainware_source))
        generate_blank_brainware_form(
            source_path=brainware_source,
            template_path=BRAINWARE_TEMPLATE_PATH,
            output_path=blank_path,
        )
        generated["blank"] = blank_path

        gt = {
            "Name": "SHOMBHUNATH KARAN",
            "Registration_Number": "23013001548 of 2023-2024",
            "Roll_Number": "23010346688",
            "Programme": "Bachelor of Computer Applications (Honours)",
            "Semester": "7th",
            "Gender": "Male",
            "Date": "10/12/2026",
            "Course_Code": "BCA77207 (Pr)",
            "Course_Name": "Image Processing",
        }
        presets = {
            "sample_clean": dict(tilt_deg=0.0, shadow_strength=0.0, noise_sigma=0.0, salt_pepper_prob=0.0, seed=101),
            "sample_tilted_shadow": dict(tilt_deg=3.5, shadow_strength=0.35, noise_sigma=6.0, salt_pepper_prob=0.002, seed=202),
            "sample_noisy_scan": dict(tilt_deg=-2.8, shadow_strength=0.25, noise_sigma=12.0, salt_pepper_prob=0.006, seed=303),
        }
        for name, cfg in presets.items():
            img_path = output_dir / f"{name}.png"
            meta_path = output_dir / f"{name}_ground_truth.json"
            out_img = base_img.copy() if cfg["noise_sigma"] == 0 and cfg["tilt_deg"] == 0 else apply_scanner_artifacts(base_img, **cfg)
            cv2.imwrite(str(img_path), out_img)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(gt, f, indent=2)
            generated[name] = img_path
        return generated

    generate_blank_form(template_path=template_path, output_path=blank_path)
    generated["blank"] = blank_path

    candidate_values = {
        "Name_of_the_Candidate": "SHOMBHUNATH KARAN",
        "Registration_Number": "23013001548",
        "Roll_Number": "23010346688",
        "Programme": "BACHELOR OF COMPUTER APPLICATIONS HONOURS",
        "Semester": "7th",
        "Gender": "MALE",
        "Course_Code": "BCA77207 PR",
        "Course_Name": "IMAGE PROCESSING",
    }

    presets = {
        "sample_clean": {
            "values": dict(candidate_values),
            "tilt_deg": 0.0,
            "shadow_strength": 0.0,
            "noise_sigma": 2.0,
            "salt_pepper_prob": 0.0,
            "seed": 101,
        },
        "sample_tilted_shadow": {
            "values": dict(candidate_values),
            "tilt_deg": 3.5,
            "shadow_strength": 0.35,
            "noise_sigma": 6.0,
            "salt_pepper_prob": 0.002,
            "seed": 202,
        },
        "sample_noisy_scan": {
            "values": dict(candidate_values),
            "tilt_deg": -2.8,
            "shadow_strength": 0.25,
            "noise_sigma": 12.0,
            "salt_pepper_prob": 0.006,
            "seed": 303,
        },
    }

    for name, cfg in presets.items():
        img_path = output_dir / f"{name}.png"
        meta_path = output_dir / f"{name}_ground_truth.json"
        _, gt = generate_synthetic_filled_form(
            field_values=cfg["values"],
            template_path=template_path,
            output_path=img_path,
            tilt_deg=cfg["tilt_deg"],
            shadow_strength=cfg["shadow_strength"],
            noise_sigma=cfg["noise_sigma"],
            salt_pepper_prob=cfg["salt_pepper_prob"],
            seed=cfg["seed"],
        )
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(gt, f, indent=2)
        generated[name] = img_path

    return generated
