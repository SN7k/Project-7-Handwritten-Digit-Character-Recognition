"""Tier 3 cursive word & line sequence OCR engine (IAM-domain TrOCR with graceful fallback)."""

from dataclasses import dataclass
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_TROCR_MODEL_ID = "microsoft/trocr-small-handwritten"


@dataclass
class LinePrediction:
    """Recognized cursive text line with estimated sequence confidence."""

    text: str
    confidence: float


def _prepare_chunk_for_trocr(
    gray_patch: np.ndarray,
    thicken_strokes: bool = False,
) -> np.ndarray:
    """Pad a tight white-paper line/word crop cleanly for 384x384 TrOCR decoding."""
    crop = gray_patch.copy()
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if thicken_strokes and crop.size > 0:
        crop = cv2.erode(crop, np.ones((2, 2), np.uint8), iterations=1)
    padded = cv2.copyMakeBorder(crop, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def prepare_line_chunks(
    line_bin: np.ndarray,
    line_gray_or_clean: np.ndarray,
    max_chunk_width: int = 560,
    min_line_ink: int = 240,
    thicken_strokes: bool = False,
) -> List[np.ndarray]:
    """Extract legible word-grouped chunks from a single horizontal text line binary+gray pair."""
    if line_bin.size == 0 or np.count_nonzero(line_bin) == 0:
        return []

    # Remove tiny isolated specks before computing horizontal line extents so right-margin noise
    # cannot stretch a short line ("DFS vs BFS") into empty space.
    clean_line = line_bin.copy()
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(clean_line, connectivity=8)
    if n_lbl > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = areas >= 24
        keep[0] = False
        # Preserve medium punctuation / dots near bigger components while dropping distant dust
        if np.any(keep):
            main_xs = stats[keep, cv2.CC_STAT_LEFT]
            main_x2s = stats[keep, cv2.CC_STAT_LEFT] + stats[keep, cv2.CC_STAT_WIDTH]
            x_lo = int(np.min(main_xs)) - 35
            x_hi = int(np.max(main_x2s)) + 35
            for idx in range(1, n_lbl):
                if not keep[idx] and areas[idx] >= 8:
                    cx = int(stats[idx, cv2.CC_STAT_LEFT])
                    if x_lo <= cx <= x_hi:
                        keep[idx] = True
        clean_line = np.where(keep[lbls], 255, 0).astype(np.uint8)

    coords = np.column_stack(np.where(clean_line > 0))
    if len(coords) < min_line_ink:
        return []

    cy1, cx1 = coords.min(axis=0)
    cy2, cx2 = coords.max(axis=0) + 1
    sub_bin = clean_line[cy1:cy2, cx1:cx2]
    raw_gray = line_gray_or_clean[cy1:cy2, cx1:cx2]
    if raw_gray.ndim == 3:
        raw_gray = cv2.cvtColor(raw_gray, cv2.COLOR_BGR2GRAY)
    # Erase isolated faint bleed-through pixels outside kept foreground stroke components
    keep_zone = cv2.dilate(sub_bin, np.ones((3, 3), np.uint8), iterations=1) > 0
    sub_gray = np.where(keep_zone, raw_gray, np.uint8(255))
    lh, lw = sub_bin.shape[:2]

    col_any = np.sum(sub_bin > 0, axis=0) > 0
    active_cols = int(np.sum(col_any))
    min_cols = max(8, min_line_ink // 10)
    if lh < 10 or active_cols < min_cols or (active_cols / float(max(1, lw))) < 0.08:
        return []

    # Reject long ultra-thin ruled line remnants that aren't true text
    active_heights = np.sum(sub_bin[:, col_any] > 0, axis=0)
    if lh < 22 and active_cols > 120 and float(np.median(active_heights)) < 2.2:
        return []

    if lw <= max_chunk_width:
        return [_prepare_chunk_for_trocr(sub_gray, thicken_strokes=thicken_strokes)]

    # Split wide lines only at wide clean word gaps so words never cut mid-character
    col_sums = np.sum(sub_bin > 0, axis=0)
    gaps: List[Tuple[int, int, int]] = []
    gap_start: Optional[int] = None
    for x in range(lw):
        if col_sums[x] <= 1:
            if gap_start is None:
                gap_start = x
        elif gap_start is not None:
            if (x - gap_start) >= 10:
                gaps.append((gap_start, x, (gap_start + x) // 2))
            gap_start = None

    split_xs = [0]
    last_x = 0
    while lw - last_x > max_chunk_width:
        target = last_x + max_chunk_width
        cands = [g for g in gaps if last_x + 160 <= g[2] <= target]
        if cands:
            best_g = max(cands, key=lambda g: (g[1] - g[0], g[2]))
            split_xs.append(best_g[2])
            last_x = best_g[2]
        else:
            split_xs.append(min(lw, last_x + max_chunk_width))
            last_x += max_chunk_width
    split_xs.append(lw)

    chunks: List[np.ndarray] = []
    for x1, x2 in zip(split_xs[:-1], split_xs[1:]):
        seg_bin = sub_bin[:, x1:x2]
        sc = np.column_stack(np.where(seg_bin > 0))
        if len(sc) < 110:
            continue
        sy1, sx1 = sc.min(axis=0)
        sy2, sx2 = sc.max(axis=0) + 1
        if (sx2 - sx1) < 20 or (sy2 - sy1) < 10:
            continue
        crop_gray = sub_gray[sy1:sy2, x1 + sx1 : x1 + sx2]
        chunks.append(_prepare_chunk_for_trocr(crop_gray, thicken_strokes=thicken_strokes))
    return chunks


class CursiveLineOCR:
    """Lazy-loading IAM-domain TrOCR recognizer for cursive words, sentences, and notes."""

    def __init__(
        self,
        model_id: str = DEFAULT_TROCR_MODEL_ID,
        device: Optional[str] = None,
        auto_load: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None
        self._load_error: Optional[str] = None
        if auto_load:
            self.ensure_loaded()

    @property
    def is_loaded(self) -> bool:
        return self._processor is not None and self._model is not None

    @property
    def is_available(self) -> bool:
        """Return True if transformers + weights can be loaded (or are already cached)."""
        if self.is_loaded:
            return True
        if self._load_error is not None:
            return False
        try:
            import transformers  # noqa: F401
            return True
        except Exception:
            return False

    def ensure_loaded(self, local_files_only: bool = False) -> bool:
        """Load TrOCR processor and encoder-decoder weights lazily once."""
        if self.is_loaded:
            return True
        if self._load_error is not None and not local_files_only:
            return False
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            self._processor = TrOCRProcessor.from_pretrained(
                self.model_id, local_files_only=local_files_only
            )
            self._model = VisionEncoderDecoderModel.from_pretrained(
                self.model_id, local_files_only=local_files_only
            )
            self._model.to(self.device)
            self._model.eval()
            return True
        except Exception as exc:
            self._load_error = str(exc)
            self._processor = None
            self._model = None
            return False

    def recognize_crops(
        self,
        crops_bgr: List[np.ndarray],
        batch_size: int = 8,
        max_new_tokens: int = 32,
    ) -> List[LinePrediction]:
        """Run batched sequence decoding across a list of padded line/word crops."""
        if not crops_bgr:
            return []
        if not self.ensure_loaded():
            return [LinePrediction(text="", confidence=0.0) for _ in crops_bgr]

        results: List[LinePrediction] = []
        for start in range(0, len(crops_bgr), batch_size):
            batch = crops_bgr[start : start + batch_size]
            pils = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in batch]
            inputs = self._processor(images=pils, return_tensors="pt").pixel_values.to(self.device)

            with torch.no_grad():
                out = self._model.generate(
                    inputs,
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=1.25,
                    no_repeat_ngram_size=3,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            seqs = out.sequences
            decoded = self._processor.batch_decode(seqs, skip_special_tokens=True)

            # Estimate sequence confidence from generated token probabilities when scores are present
            confs: List[float] = []
            scores = getattr(out, "scores", None)
            if scores:
                step_probs = [torch.softmax(step_logits, dim=-1) for step_logits in scores]
                eos_id = getattr(self._processor.tokenizer, "eos_token_id", None)
                pad_id = getattr(self._processor.tokenizer, "pad_token_id", None)
                for b_idx in range(seqs.shape[0]):
                    tok_probs: List[float] = []
                    for s_idx, sp in enumerate(step_probs):
                        tok_col = s_idx + 1
                        if tok_col >= seqs.shape[1]:
                            break
                        tok_id = int(seqs[b_idx, tok_col].item())
                        if tok_id in (eos_id, pad_id):
                            break
                        tok_probs.append(float(sp[b_idx, tok_id].item()))
                    confs.append(float(np.mean(tok_probs)) if tok_probs else 0.72)
            else:
                confs = [0.78] * len(decoded)

            for text, conf in zip(decoded, confs):
                results.append(LinePrediction(text=text.strip(), confidence=float(np.clip(conf, 0.0, 1.0))))
        return results

    def recognize_lines(
        self,
        line_pairs: List[Tuple[np.ndarray, np.ndarray]],
        max_chunk_width: int = 560,
        min_line_ink: int = 240,
        min_chunk_confidence: float = 0.34,
        thicken_strokes: bool = False,
    ) -> List[LinePrediction]:
        """Recognize multiple (binary_line, clean_gray_line) pairs with word chunking."""
        if not line_pairs:
            return []
        chunk_slices: List[Tuple[int, int]] = []
        all_crops: List[np.ndarray] = []

        for l_bin, l_gray in line_pairs:
            chunks = prepare_line_chunks(
                l_bin,
                l_gray,
                max_chunk_width=max_chunk_width,
                min_line_ink=min_line_ink,
                thicken_strokes=thicken_strokes,
            )
            s = len(all_crops)
            all_crops.extend(chunks)
            chunk_slices.append((s, len(all_crops)))

        if not all_crops:
            return [LinePrediction(text="", confidence=0.0) for _ in line_pairs]

        chunk_preds = self.recognize_crops(all_crops)
        line_preds: List[LinePrediction] = []
        for s, e in chunk_slices:
            sub = [p for p in chunk_preds[s:e] if p.text and p.confidence >= min_chunk_confidence]
            if not sub:
                line_preds.append(LinePrediction(text="", confidence=0.0))
            else:
                joined = " ".join(p.text for p in sub).strip()
                mean_c = float(np.mean([p.confidence for p in sub]))
                line_preds.append(LinePrediction(text=joined, confidence=mean_c))
        return line_preds
