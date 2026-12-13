"""Central configuration, filesystem paths, label mappings, and pipeline settings."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
FORM_TEMPLATES_DIR = DATA_DIR / "form_templates"
SAMPLE_FORMS_DIR = DATA_DIR / "sample_forms"

MODELS_DIR = PROJECT_ROOT / "models"
DIGIT_MODEL_PATH = MODELS_DIR / "digit_cnn.pt"
CHAR_MODEL_PATH = MODELS_DIR / "char_cnn.pt"
CLASS_MAPPINGS_PATH = MODELS_DIR / "class_mappings.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

IMAGE_SIZE = 28
INNER_CHAR_SIZE = 20

DIGIT_LABELS: List[str] = [str(i) for i in range(10)]

# Official EMNIST Balanced 47-class mapping: 0-9, A-Z, and 11 distinct lowercase letters.
EMNIST_BALANCED_LABELS: List[str] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
    "a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t",
]

DEFAULT_FORM_TEMPLATE_PATH = FORM_TEMPLATES_DIR / "student_form.json"
BRAINWARE_TEMPLATE_PATH = FORM_TEMPLATES_DIR / "brainware_exam_cover.json"


def ensure_project_dirs() -> None:
    """Create standard workspace directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        FORM_TEMPLATES_DIR,
        SAMPLE_FORMS_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass
class PreprocessingConfig:
    """Parameters governing image denoising, illumination cleanup, and binarization."""

    denoise_method: Literal["bilateral", "median", "nlm", "gaussian", "none"] = "bilateral"
    denoise_strength: int = 5
    binarize_method: Literal["adaptive", "otsu", "sauvola"] = "adaptive"
    adaptive_block_size: int = 25
    adaptive_c: int = 12
    sauvola_window: int = 25
    sauvola_k: float = 0.2
    remove_shadows: bool = True
    shadow_kernel_size: int = 51
    deskew: bool = True
    max_skew_angle: float = 12.0
    morph_cleanup: bool = True
    min_noise_area: int = 10
    auto_crop_page: bool = True
    suppress_bleed_through: bool = True


@dataclass
class SegmentationConfig:
    """Parameters governing field/line slicing, character segmentation, and normalization."""

    min_char_area: int = 16
    max_char_area_ratio: float = 0.35
    min_char_height: int = 8
    min_char_width: int = 3
    merge_broken_vertical: bool = True
    split_touching_chars: bool = True
    touching_width_ratio: float = 1.55
    word_space_ratio: float = 0.46
    row_overlap_ratio: float = 0.45
    strip_box_borders: bool = True
    remove_ruled_lines: bool = True
    inner_size: int = INNER_CHAR_SIZE
    canvas_size: int = IMAGE_SIZE
    pad_margin: int = 2


@dataclass
class FormPipelineConfig:
    """Combined configuration for preprocessing, segmentation, and recognition."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    confidence_threshold: float = 0.70
    prefer_digit_model: bool = True
    use_cursive_ocr: bool = True
    overlay_style: Literal["purple", "confidence"] = "purple"


DEFAULT_CLASS_MAPPINGS: Dict[str, List[str]] = {
    "mnist": DIGIT_LABELS,
    "emnist_balanced": EMNIST_BALANCED_LABELS,
}
