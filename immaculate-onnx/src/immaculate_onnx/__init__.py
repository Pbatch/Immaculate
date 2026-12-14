"""The models for Immaculate's ONNX-backed checks."""

from pathlib import Path

SSCD_MODEL = Path(__file__).parent / "sscd.onnx"
"""SSCD's `sscd_disc_mixup` model quantised to int8 for ONNX Runtime. Meta's weights are MIT
licensed; see `SSCD_LICENSE` in the same folder."""
SSCD_DISTILLED_MODEL = Path(__file__).parent / "sscd_distilled.onnx"
"""A MobileNetV4 Conv-S student trained to reproduce SSCD's embeddings, with fp16 weights and
fp32 maths, made by `dev/export_mobilenetv4_onnx.py`. Its trunk starts from timm's
ImageNet-trained weights (Apache 2.0), and it was distilled from SSCD (`SSCD_LICENSE`) on
Conceptual Captions 3M images."""
ORIENTATION_MODEL = Path(__file__).parent / "orientation.onnx"
"""A distilled 4-way MobileNetV4 Conv-S orientation classifier (`[0°, 90° CW, 180°, 270° CW]`)
at 192x192, with fp16 weights and fp32 maths, made by `dev/export_vertical_flip_onnx.py`."""
MODELS: dict[str, Path] = {
    "sscd": SSCD_MODEL,
    "sscd_distilled": SSCD_DISTILLED_MODEL,
    "orientation": ORIENTATION_MODEL,
}
"""The ONNX model each check or method runs."""
