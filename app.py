"""Apple Preview & Google Image Scan inspired UI for Project 7."""

import html
import json
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    CHAR_MODEL_PATH,
    DEFAULT_FORM_TEMPLATE_PATH,
    DIGIT_MODEL_PATH,
    FIGURES_DIR,
    FormPipelineConfig,
    METRICS_DIR,
    PreprocessingConfig,
    SAMPLE_FORMS_DIR,
    SegmentationConfig,
    ensure_project_dirs,
)
from src.form_generator import generate_default_samples, generate_synthetic_filled_form
from src.form_processor import (
    FormProcessingResult,
    FormProcessor,
    export_records_csv,
    export_records_json,
)
from src.inference import HandwritingRecognizer


st.set_page_config(
    page_title="Document Scan",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="collapsed",
)


CUSTOM_CSS = """
<style>
    /* Apple macOS light surface & typography */
    .stApp {
        background-color: #F5F5F7;
        color: #1D1D1F;
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Segoe UI", Roboto, sans-serif;
    }

    /* Remove Streamlit default top chrome & sidebar */
    [data-testid="collapsedControl"],
    section[data-testid="stSidebar"],
    [data-testid="stToolbar"],
    #MainMenu {
        display: none !important;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1340px;
    }

    /* Header title */
    .app-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #1D1D1F;
        margin: 0;
        line-height: 1.2;
    }

    /* Static Apple neutral status pills (no dots) */
    .pill-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: flex-end;
        align-items: center;
    }
    .apple-pill {
        display: inline-flex;
        align-items: center;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background-color: #E8E8ED;
        color: #3A3A3C;
        letter-spacing: -0.01em;
    }

    /* Elevated Apple surface cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid rgba(0, 0, 0, 0.07);
        border-radius: 18px;
        box-shadow: 0 2px 14px rgba(0, 0, 0, 0.035);
        padding: 1.15rem 1.25rem;
    }

    /* Apple iOS/macOS segmented pill track */
    [data-baseweb="button-group"] {
        background: #E5E5EA;
        padding: 3px;
        border-radius: 12px;
        gap: 2px;
        width: fit-content;
    }
    [data-baseweb="button-group"] button {
        border: none !important;
        border-radius: 9px !important;
        background: transparent !important;
        color: #3A3A3C !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        padding: 0.34rem 0.85rem !important;
        box-shadow: none !important;
    }
    [data-baseweb="button-group"] button[aria-checked="true"],
    [data-baseweb="button-group"] button[aria-pressed="true"] {
        background: #FFFFFF !important;
        color: #1D1D1F !important;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.10) !important;
    }

    /* Section micro-headers inside Inspector */
    .inspector-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.045em;
        color: #86868B;
        margin: 0.25rem 0 0.45rem 0;
    }

    /* Apple Settings-style grouped field list */
    .apple-group {
        background: #F9F9FB;
        border: 1px solid #E5E5EA;
        border-radius: 14px;
        overflow: hidden;
        margin-bottom: 0.85rem;
    }
    .apple-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 14px;
        border-bottom: 1px solid #E5E5EA;
        gap: 12px;
    }
    .apple-row:last-child {
        border-bottom: none;
    }
    .apple-row-left {
        display: flex;
        flex-direction: column;
        gap: 2px;
        min-width: 0;
    }
    .apple-row-key {
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        color: #86868B;
    }
    .apple-row-val {
        font-size: 0.98rem;
        font-weight: 600;
        color: #1D1D1F;
        font-family: "SF Mono", Consolas, monospace;
        word-break: break-word;
    }

    /* Static neutral Apple confidence pill */
    .score-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: #E5E5EA;
        color: #3A3A3C;
        white-space: nowrap;
        flex-shrink: 0;
    }

    /* Muted single-line scan metadata */
    .scan-meta-line {
        font-size: 0.80rem;
        color: #86868B;
        margin-top: 8px;
        text-align: center;
    }

    /* Rounded scan preview frame */
    [data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid #E5E5EA;
    }

    /* Clean pill action buttons */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        border: 1px solid #D2D2D7;
        background: #FFFFFF;
        color: #1D1D1F;
        padding: 0.48rem 0.95rem;
    }
    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {
        background: #0071E3;
        border-color: #0071E3;
        color: #FFFFFF;
    }
</style>
"""


@st.cache_resource
def load_recognizer() -> HandwritingRecognizer:
    """Load DigitCNN and CharCNN checkpoints once across Streamlit reruns."""
    return HandwritingRecognizer(
        digit_model_path=DIGIT_MODEL_PATH,
        char_model_path=CHAR_MODEL_PATH,
    )


def ensure_sample_forms() -> Dict[str, Path]:
    """Generate default blank and synthetic noisy sample forms on first launch."""
    ensure_project_dirs()
    expected = {
        "blank": SAMPLE_FORMS_DIR / "student_form_blank.png",
        "sample_clean": SAMPLE_FORMS_DIR / "sample_clean.png",
        "sample_tilted_shadow": SAMPLE_FORMS_DIR / "sample_tilted_shadow.png",
        "sample_noisy_scan": SAMPLE_FORMS_DIR / "sample_noisy_scan.png",
    }
    if not all(expected[k].exists() for k in ("blank", "sample_clean", "sample_tilted_shadow", "sample_noisy_scan")):
        generate_default_samples(DEFAULT_FORM_TEMPLATE_PATH, SAMPLE_FORMS_DIR)
    return expected


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale OpenCV array into RGB for display."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_uploaded_image(uploaded_file) -> np.ndarray:
    """Decode uploaded image bytes into BGR OpenCV ndarray."""
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the uploaded image file.")
    return image


def render_top_header(recognizer: HandwritingRecognizer) -> tuple[str, FormPipelineConfig, bool]:
    """Render minimal single-row Apple header with mode control, static model pills, and settings."""
    d_acc = recognizer.digit_metrics.get("best_val_acc")
    c_acc = recognizer.char_metrics.get("best_val_acc")
    d_label = (
        f"DigitCNN {d_acc*100:.1f}%"
        if isinstance(d_acc, float)
        else ("DigitCNN Ready" if recognizer.has_digit_model else "DigitCNN Missing")
    )
    c_label = (
        f"CharCNN {c_acc*100:.1f}%"
        if isinstance(c_acc, float)
        else ("CharCNN Ready" if recognizer.has_char_model else "CharCNN Missing")
    )

    col_brand, col_nav, col_right = st.columns([1.15, 1.85, 1.45], vertical_alignment="center")
    with col_brand:
        st.markdown('<h1 class="app-title">Document Scan</h1>', unsafe_allow_html=True)

    with col_nav:
        mode = st.segmented_control(
            "Mode",
            options=["Form Scanner", "Text & Line", "Templates & Metrics"],
            default="Form Scanner",
            label_visibility="collapsed",
        )

    with col_right:
        p_col, s_col = st.columns([1.65, 0.75], vertical_alignment="center")
        with p_col:
            st.markdown(
                f"""
                <div class="pill-strip">
                    <span class="apple-pill">{html.escape(d_label)}</span>
                    <span class="apple-pill">{html.escape(c_label)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s_col:
            with st.popover("Settings", width="stretch"):
                st.markdown("##### Preprocessing")
                remove_shadows = st.toggle("Shadow Normalization", value=True)
                denoise_method = st.selectbox(
                    "Noise Filter",
                    options=["bilateral", "median", "nlm", "gaussian", "none"],
                    index=0,
                )
                denoise_strength = st.slider("Denoise Strength", 1, 11, 5, step=2)
                binarize_method = st.selectbox(
                    "Binarization",
                    options=["adaptive", "sauvola", "otsu"],
                    index=0,
                )
                adaptive_block = st.slider("Threshold Window", 11, 61, 25, step=2)
                adaptive_c = st.slider("Threshold Offset", 2, 25, 12, step=1)
                deskew = st.toggle("Auto-Deskew Scan", value=True)
                morph_cleanup = st.toggle("Speck Noise Removal", value=True)

                st.divider()
                st.markdown("##### Segmentation & Recognition")
                remove_ruled = st.toggle("Remove Ruled Lines", value=True)
                split_touching = st.toggle("Split Touching Characters", value=True)
                merge_broken = st.toggle("Merge Broken Marks", value=True)
                prefer_digit = st.toggle("DigitCNN for Numbers", value=True)
                uppercase_alpha = st.toggle("Force Uppercase Text", value=False)

                if st.button("Reload Models", width="stretch"):
                    load_recognizer.clear()
                    st.rerun()

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    prep_cfg = PreprocessingConfig(
        denoise_method=denoise_method,
        denoise_strength=denoise_strength,
        binarize_method=binarize_method,
        adaptive_block_size=adaptive_block,
        adaptive_c=adaptive_c,
        sauvola_window=adaptive_block,
        remove_shadows=remove_shadows,
        deskew=deskew,
        morph_cleanup=morph_cleanup,
    )
    seg_cfg = SegmentationConfig(
        merge_broken_vertical=merge_broken,
        split_touching_chars=split_touching,
        remove_ruled_lines=remove_ruled,
    )
    cfg = FormPipelineConfig(
        preprocessing=prep_cfg,
        segmentation=seg_cfg,
        prefer_digit_model=prefer_digit,
    )
    return mode or "Form Scanner", cfg, uppercase_alpha


def render_preview_pane(result: Optional[FormProcessingResult], key_prefix: str) -> None:
    """Render pure left-side visual preview with single-row stage toggle."""
    with st.container(border=True):
        if result is None:
            st.markdown(
                "<div style='padding: 6rem 1rem; text-align: center; color: #86868B;'>"
                "Select a sample or upload a scanned document on the right to preview."
                "</div>",
                unsafe_allow_html=True,
            )
            return

        prep = result.preprocessing
        stage = st.segmented_control(
            "Preview Layer",
            options=["Overlay", "Denoised", "Binarized", "Aligned"],
            default="Overlay",
            key=f"{key_prefix}_stage",
            label_visibility="collapsed",
        )

        if stage == "Denoised":
            img_to_show = prep.denoised
        elif stage == "Binarized":
            img_to_show = prep.binary_clean
        elif stage == "Aligned":
            img_to_show = (
                result.aligned.binary
                if (result.aligned is not None and result.aligned.aligned)
                else prep.deskewed_binary
            )
        else:
            img_to_show = bgr_to_rgb(result.annotated_image)

        st.image(img_to_show, width="stretch")

        total_chars = sum(len(f.characters) for f in result.fields)
        align_txt = (
            "Aligned (4 Fiducials)"
            if (result.aligned is not None and result.aligned.aligned)
            else f"Skew {prep.skew_angle:.1f}°"
        )
        conf_txt = f"{result.overall_confidence*100:.0f}% mean confidence" if result.models_available else "Models pending"
        st.markdown(
            f'<div class="scan-meta-line">{html.escape(align_txt)} · '
            f'{len(result.fields)} regions · {total_chars} characters · {html.escape(conf_txt)}</div>',
            unsafe_allow_html=True,
        )


def render_character_inspector(result: FormProcessingResult) -> None:
    """Collapsible 28x28 normalized character crop strip below workspace."""
    with st.expander("Character Patches (28×28)"):
        has_any = False
        for fld in result.fields:
            if not fld.characters:
                continue
            has_any = True
            st.markdown(f"**{fld.label}** · `{fld.text}`")
            cols_per_row = 12
            for start in range(0, min(len(fld.characters), 36), cols_per_row):
                batch = fld.characters[start : start + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, ch in zip(cols, batch):
                    col.image(ch.patch, width=44, clamp=True)
                    col.caption(f"{ch.char} ({ch.confidence*100:.0f}%)")
            if len(fld.characters) > 36:
                st.caption(f"Showing 36 of {len(fld.characters)} patches.")
        if not has_any:
            st.caption("No segmented characters detected.")


def render_form_scanner_mode(
    processor: FormProcessor,
    samples: Dict[str, Path],
    uppercase_alpha: bool,
) -> None:
    """Two-pane Apple Preview (left) + Inspector & Export (right) for forms."""
    col_preview, col_inspector = st.columns([1.35, 1.0], gap="large")

    image: Optional[np.ndarray] = None
    ground_truth: Optional[Dict[str, str]] = None

    with col_inspector:
        with st.container(border=True):
            st.markdown('<div class="inspector-label">Document Source</div>', unsafe_allow_html=True)
            source_choice = st.selectbox(
                "Source",
                options=[
                    "Sample: Clean",
                    "Sample: Tilted & Shadow",
                    "Sample: Noisy",
                    "Upload Image",
                ],
                index=0,
                label_visibility="collapsed",
            )

            sample_map = {
                "Sample: Clean": "sample_clean",
                "Sample: Tilted & Shadow": "sample_tilted_shadow",
                "Sample: Noisy": "sample_noisy_scan",
            }
            if source_choice in sample_map:
                key = sample_map[source_choice]
                img_path = samples[key]
                image = cv2.imread(str(img_path))
                gt_path = img_path.with_name(f"{key}_ground_truth.json")
                if gt_path.exists():
                    ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))
            else:
                uploaded = st.file_uploader(
                    "Upload filled form (PNG / JPG)",
                    type=["png", "jpg", "jpeg"],
                    key="form_upload_v3",
                    label_visibility="collapsed",
                )
                if uploaded is not None:
                    image = decode_uploaded_image(uploaded)

            result = (
                processor.process_structured_form(
                    image,
                    template_path=None,
                    uppercase_alpha=uppercase_alpha,
                )
                if image is not None
                else None
            )

            st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
            st.markdown('<div class="inspector-label">Extracted Fields</div>', unsafe_allow_html=True)

            if result is None:
                st.caption("Upload a form image above to extract fields.")
            else:
                edit_mode = st.toggle("Edit values", value=False)
                if not edit_mode:
                    rows_html = []
                    for fld in result.fields:
                        val_display = fld.text if fld.text else "—"
                        pill_txt = f"{fld.mean_confidence*100:.0f}%" if result.models_available else "—"
                        rows_html.append(
                            f'<div class="apple-row">'
                            f'<div class="apple-row-left">'
                            f'<span class="apple-row-key">{html.escape(fld.label)}</span>'
                            f'<span class="apple-row-val">{html.escape(val_display)}</span>'
                            f'</div>'
                            f'<span class="score-pill">{html.escape(pill_txt)}</span>'
                            f'</div>'
                        )
                    st.markdown(f'<div class="apple-group">{"".join(rows_html)}</div>', unsafe_allow_html=True)
                    final_record = dict(result.extracted_data)
                else:
                    rows = []
                    for fld in result.fields:
                        row = {
                            "Field": fld.name,
                            "Value": fld.text,
                            "Score": f"{fld.mean_confidence*100:.0f}%" if result.models_available else "—",
                        }
                        if ground_truth is not None:
                            row["Expected"] = ground_truth.get(fld.name, "")
                        rows.append(row)
                    edited_df = st.data_editor(
                        pd.DataFrame(rows),
                        disabled=["Field", "Score"] + (["Expected"] if ground_truth is not None else []),
                        hide_index=True,
                        width="stretch",
                    )
                    final_record = {row["Field"]: str(row["Value"]) for _, row in edited_df.iterrows()}

                with st.expander("View JSON"):
                    st.code(export_records_json([final_record]), language="json")

                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "Export JSON",
                    data=export_records_json([final_record]),
                    file_name="extracted_form.json",
                    mime="application/json",
                    type="primary",
                    width="stretch",
                )
                dl2.download_button(
                    "Export CSV",
                    data=export_records_csv([final_record]),
                    file_name="extracted_form.csv",
                    mime="text/csv",
                    width="stretch",
                )

    with col_preview:
        render_preview_pane(result, key_prefix="form")
        if result is not None:
            render_character_inspector(result)


def render_freeform_mode(processor: FormProcessor, uppercase_alpha: bool) -> None:
    """Two-pane Apple Preview (left) + Upload, Domain & Text Output (right)."""
    col_preview, col_inspector = st.columns([1.35, 1.0], gap="large")
    result: Optional[FormProcessingResult] = None

    with col_inspector:
        with st.container(border=True):
            st.markdown('<div class="inspector-label">Input Image</div>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Upload handwritten digits or block letters",
                type=["png", "jpg", "jpeg"],
                key="freeform_upload_v3",
                label_visibility="collapsed",
            )

            st.markdown('<div class="inspector-label">Character Domain</div>', unsafe_allow_html=True)
            domain = st.segmented_control(
                "Domain",
                options=["alphanumeric", "digits", "alpha"],
                default="alphanumeric",
                format_func=lambda x: {
                    "alphanumeric": "Alphanumeric",
                    "digits": "Digits (0–9)",
                    "alpha": "Letters (A–Z)",
                }[x],
                label_visibility="collapsed",
            )

            if uploaded is not None:
                image = decode_uploaded_image(uploaded)
                result = processor.process_freeform(
                    image,
                    field_type=domain or "alphanumeric",
                    uppercase_alpha=uppercase_alpha,
                )

            st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
            st.markdown('<div class="inspector-label">Recognized Output</div>', unsafe_allow_html=True)

            if result is None:
                st.caption("Upload an image of separated digits or block letters to extract text.")
            elif not result.fields:
                st.caption("No characters detected. Adjust threshold settings under Settings.")
            else:
                full_text = "\n".join(f.text for f in result.fields)
                st.text_area("Output", value=full_text, height=240, label_visibility="collapsed")
                st.caption("Optimized for separated digits, block letters, and form entries.")
                st.download_button(
                    "Export JSON",
                    data=export_records_json([result.extracted_data]),
                    file_name="freeform_scan.json",
                    mime="application/json",
                    type="primary",
                    width="stretch",
                )

    with col_preview:
        render_preview_pane(result, key_prefix="freeform")
        if result is not None:
            render_character_inspector(result)


def render_templates_and_reports_mode(
    processor: FormProcessor,
    samples: Dict[str, Path],
    uppercase_alpha: bool,
) -> None:
    """Printable blank form, synthetic scan builder, and Colab evaluation charts."""
    c_blank, c_sim = st.columns([1.0, 1.35], gap="large")

    with c_blank:
        with st.container(border=True):
            st.markdown('<div class="inspector-label">Printable Blank Form</div>', unsafe_allow_html=True)
            st.image(str(samples["blank"]), width="stretch")
            st.caption("Keep the 4 corner squares visible when capturing a photo or scan.")
            st.download_button(
                "Download Blank Form (PNG)",
                data=samples["blank"].read_bytes(),
                file_name="student_form_blank.png",
                mime="image/png",
                type="primary",
                width="stretch",
            )

    with c_sim:
        with st.container(border=True):
            st.markdown('<div class="inspector-label">Synthetic Scan Builder</div>', unsafe_allow_html=True)
            with st.form("synthetic_scan_form"):
                r1, r2 = st.columns(2)
                f_name = r1.text_input("Name of the Candidate", value="SHOMBHUNATH KARAN")
                f_reg = r2.text_input("Registration Number (2023-2024)", value="23013001548")
                r3, r4 = st.columns(2)
                f_roll = r3.text_input("Roll Number", value="23010346688")
                f_prog = r4.text_input("Programme", value="Bachelor of Computer Applications (Honours)")
                r5, r6 = st.columns(2)
                f_sem = r5.text_input("Semester", value="7th")
                f_gen = r6.text_input("Gender", value="Male")
                r7, r8 = st.columns(2)
                f_code = r7.text_input("Course Code", value="BCA77207 (Pr)")
                f_cname = r8.text_input("Course Name", value="Image Processing")

                s1, s2, s3 = st.columns(3)
                tilt = s1.slider("Tilt (°)", -8.0, 8.0, 3.0, 0.5)
                shadow = s2.slider("Shadow", 0.0, 0.55, 0.30, 0.05)
                noise = s3.slider("Noise", 0.0, 20.0, 8.0, 1.0)
                run_sim = st.form_submit_button("Generate & Scan Form", type="primary", width="stretch")

            if run_sim:
                sim_img, _ = generate_synthetic_filled_form(
                    field_values={
                        "Name_of_the_Candidate": f_name,
                        "Registration_Number": f_reg,
                        "Roll_Number": f_roll,
                        "Programme": f_prog,
                        "Semester": f_sem,
                        "Gender": f_gen,
                        "Course_Code": f_code,
                        "Course_Name": f_cname,
                    },
                    tilt_deg=tilt,
                    shadow_strength=shadow,
                    noise_sigma=noise,
                    salt_pepper_prob=0.002 if noise > 0 else 0.0,
                )
                sim_res = processor.process_structured_form(sim_img, uppercase_alpha=uppercase_alpha)
                st.image(bgr_to_rgb(sim_res.annotated_image), width="stretch")
                st.json(sim_res.extracted_data)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="inspector-label">Model Evaluation Reports</div>', unsafe_allow_html=True)
        fig_files = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
        metric_files = sorted(METRICS_DIR.glob("*_eval.json")) if METRICS_DIR.exists() else []

        if not fig_files and not metric_files:
            st.caption("Run `notebooks/train_colab.ipynb` and extract `project7_trained_artifacts.zip` to populate plots.")
        else:
            if metric_files:
                cols = st.columns(len(metric_files))
                for col, mf in zip(cols, metric_files):
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    col.metric(
                        f"{data['dataset'].upper()} Accuracy",
                        f"{data['test_accuracy']*100:.2f}%",
                        delta=f"Macro F1 {data['macro_f1']*100:.2f}%",
                    )
            for i in range(0, len(fig_files), 2):
                row_cols = st.columns(2)
                for col, fp in zip(row_cols, fig_files[i : i + 2]):
                    col.image(str(fp), caption=fp.name, width="stretch")


def main() -> None:
    """Application entrypoint."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    samples = ensure_sample_forms()
    recognizer = load_recognizer()
    mode, pipeline_cfg, uppercase_alpha = render_top_header(recognizer)
    processor = FormProcessor(recognizer=recognizer, config=pipeline_cfg)

    if mode == "Text & Line":
        render_freeform_mode(processor, uppercase_alpha)
    elif mode == "Templates & Metrics":
        render_templates_and_reports_mode(processor, samples, uppercase_alpha)
    else:
        render_form_scanner_mode(processor, samples, uppercase_alpha)


if __name__ == "__main__":
    main()
