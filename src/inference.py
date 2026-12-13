"""Fast CPU/GPU batch inference with field-type logit masking."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.config import CHAR_MODEL_PATH, DIGIT_MODEL_PATH
from src.model import HandwritingCNN, load_checkpoint


@dataclass
class CharPrediction:
    """Prediction output for a single segmented 28x28 character patch."""

    label: str
    confidence: float
    top_k: List[Tuple[str, float]]


class HandwritingRecognizer:
    """Wrapper managing DigitCNN and CharCNN checkpoints for field-aware recognition."""

    def __init__(
        self,
        digit_model_path: Path = DIGIT_MODEL_PATH,
        char_model_path: Path = CHAR_MODEL_PATH,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.digit_model: Optional[HandwritingCNN] = None
        self.digit_classes: List[str] = []
        self.digit_metrics: Dict = {}

        self.char_model: Optional[HandwritingCNN] = None
        self.char_classes: List[str] = []
        self.char_metrics: Dict = {}

        if digit_model_path.exists():
            self.digit_model, self.digit_classes, self.digit_metrics = load_checkpoint(
                digit_model_path, device=self.device
            )

        if char_model_path.exists():
            self.char_model, self.char_classes, self.char_metrics = load_checkpoint(
                char_model_path, device=self.device
            )

    @property
    def has_digit_model(self) -> bool:
        return self.digit_model is not None

    @property
    def has_char_model(self) -> bool:
        return self.char_model is not None

    @property
    def has_any_model(self) -> bool:
        return self.has_digit_model or self.has_char_model

    def can_predict(self, field_type: str = "alphanumeric") -> bool:
        """Check whether an appropriate model is loaded for the requested field type."""
        ft = field_type.lower()
        if ft == "digits":
            return self.has_digit_model or self.has_char_model
        return self.has_char_model or self.has_digit_model

    @staticmethod
    def _patches_to_tensor(patches: List[np.ndarray], device: str) -> torch.Tensor:
        """Convert list of 28x28 uint8 patches into normalized (N, 1, 28, 28) tensor."""
        arr = np.stack(patches, axis=0).astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(arr).unsqueeze(1).to(device)
        return tensor

    def _select_model_and_mask(
        self,
        field_type: str,
        prefer_digit_model: bool = True,
    ) -> Tuple[Optional[HandwritingCNN], List[str], Optional[List[int]]]:
        """Select optimal model and allowed class indices for a given form field type."""
        ft = field_type.lower()
        if ft == "digits":
            if self.digit_model is not None and prefer_digit_model:
                return self.digit_model, self.digit_classes, None
            if self.char_model is not None:
                allowed = [i for i, lbl in enumerate(self.char_classes) if lbl.isdigit()]
                return self.char_model, self.char_classes, allowed
            if self.digit_model is not None:
                return self.digit_model, self.digit_classes, None
            return None, [], None

        if ft == "alpha":
            if self.char_model is not None:
                allowed = [i for i, lbl in enumerate(self.char_classes) if lbl.isalpha()]
                return self.char_model, self.char_classes, allowed
            return None, [], None

        # alphanumeric / auto
        if self.char_model is not None:
            return self.char_model, self.char_classes, None
        if self.digit_model is not None:
            return self.digit_model, self.digit_classes, None
        return None, [], None

    def predict_patches(
        self,
        patches: List[np.ndarray],
        field_type: str = "alphanumeric",
        prefer_digit_model: bool = True,
        uppercase_alpha: bool = False,
        top_k: int = 3,
    ) -> List[CharPrediction]:
        """Classify a batch of 28x28 character patches with optional domain masking."""
        if not patches:
            return []

        model, class_names, allowed_indices = self._select_model_and_mask(
            field_type=field_type,
            prefer_digit_model=prefer_digit_model,
        )
        if model is None:
            return [
                CharPrediction(label="?", confidence=0.0, top_k=[("?", 0.0)])
                for _ in patches
            ]

        tensor = self._patches_to_tensor(patches, self.device)
        with torch.no_grad():
            logits = model(tensor)
            if allowed_indices is not None and len(allowed_indices) > 0:
                mask = torch.full_like(logits, float("-inf"))
                mask[:, allowed_indices] = logits[:, allowed_indices]
                logits = mask
            probs = F.softmax(logits, dim=1)

        k = min(top_k, probs.shape[1])
        top_probs, top_idxs = torch.topk(probs, k=k, dim=1)
        top_probs_np = top_probs.cpu().numpy()
        top_idxs_np = top_idxs.cpu().numpy()

        predictions: List[CharPrediction] = []
        for row_p, row_i in zip(top_probs_np, top_idxs_np):
            candidates: List[Tuple[str, float]] = []
            for p, idx in zip(row_p, row_i):
                lbl = class_names[int(idx)]
                if uppercase_alpha and lbl.isalpha():
                    lbl = lbl.upper()
                candidates.append((lbl, float(p)))
            predictions.append(
                CharPrediction(
                    label=candidates[0][0],
                    confidence=candidates[0][1],
                    top_k=candidates,
                )
            )
        return predictions
