"""Tests for CNN architecture, checkpoint round-trip, EMNIST fix, and logit masking."""

import numpy as np
import torch
from PIL import Image

from src.config import DIGIT_LABELS, EMNIST_BALANCED_LABELS
from src.dataset import fix_emnist_orientation
from src.evaluate import evaluate_model
from src.inference import HandwritingRecognizer
from src.model import HandwritingCNN, load_checkpoint, save_checkpoint
from src.train import _run_epoch, plot_training_history


def test_cnn_forward_shapes_and_checkpoint_roundtrip(tmp_path):
    model = HandwritingCNN(num_classes=47)
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 47)

    ckpt_path = tmp_path / "char_cnn.pt"
    save_checkpoint(
        model=model,
        path=ckpt_path,
        class_names=EMNIST_BALANCED_LABELS,
        dataset_name="emnist_balanced",
        metrics={"best_val_acc": 0.89},
    )

    loaded, classes, metrics = load_checkpoint(ckpt_path, device="cpu")
    assert classes == EMNIST_BALANCED_LABELS
    assert metrics["best_val_acc"] == 0.89

    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_fix_emnist_orientation_transposes_correctly():
    arr = np.zeros((28, 28), dtype=np.uint8)
    arr[2:10, 20:24] = 255  # Asymmetric block at (rows 2..9, cols 20..23)
    pil_img = Image.fromarray(arr, mode="L")
    fixed = np.array(fix_emnist_orientation(pil_img))
    assert np.array_equal(fixed, arr.T)


def test_field_type_logit_masking(tmp_path):
    digit_model = HandwritingCNN(num_classes=10)
    char_model = HandwritingCNN(num_classes=47)

    digit_ckpt = tmp_path / "digit_cnn.pt"
    char_ckpt = tmp_path / "char_cnn.pt"
    save_checkpoint(digit_model, digit_ckpt, DIGIT_LABELS, "mnist")
    save_checkpoint(char_model, char_ckpt, EMNIST_BALANCED_LABELS, "emnist_balanced")

    recognizer = HandwritingRecognizer(digit_model_path=digit_ckpt, char_model_path=char_ckpt)
    patch = np.zeros((28, 28), dtype=np.uint8)
    patch[5:23, 12:16] = 255

    digit_preds = recognizer.predict_patches([patch], field_type="digits")
    assert len(digit_preds) == 1
    assert digit_preds[0].label.isdigit()

    alpha_preds = recognizer.predict_patches([patch], field_type="alpha")
    assert len(alpha_preds) == 1
    assert alpha_preds[0].label.isalpha()

    upper_preds = recognizer.predict_patches([patch], field_type="alpha", uppercase_alpha=True)
    assert upper_preds[0].label.isupper()


def test_train_epoch_and_evaluate_pipeline(tmp_path, monkeypatch):
    import src.evaluate as eval_mod

    monkeypatch.setattr(eval_mod, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(eval_mod, "METRICS_DIR", tmp_path / "metrics")

    x = torch.randn(24, 1, 28, 28)
    y = torch.randint(0, 10, (24,))
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=8)

    model = HandwritingCNN(num_classes=10)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    tr = _run_epoch(model, loader, criterion, device="cpu", optimizer=optimizer)
    assert tr["loss"] >= 0.0
    assert 0.0 <= tr["acc"] <= 1.0

    ckpt = tmp_path / "digit_cnn.pt"
    save_checkpoint(model, ckpt, DIGIT_LABELS, "mnist", metrics={"best_val_acc": tr["acc"]})

    history = {"train_loss": [tr["loss"]], "val_loss": [tr["loss"]], "train_acc": [tr["acc"]], "val_acc": [tr["acc"]]}
    curve_path = tmp_path / "figures" / "mnist_training_curves.png"
    plot_training_history(history, "mnist", curve_path)
    assert curve_path.exists()

    summary = evaluate_model(checkpoint_path=ckpt, dataset_name="mnist", test_loader=loader, device="cpu")
    assert summary["num_samples"] == 24
    assert (tmp_path / "figures" / "mnist_confusion_matrix.png").exists()
    assert (tmp_path / "metrics" / "mnist_eval.json").exists()

