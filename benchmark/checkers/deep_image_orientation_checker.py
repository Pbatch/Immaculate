from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from checkers.base_checker import IMAGE_EXTENSIONS, Checker, Images
from loguru import logger
from PIL import Image, ImageOps

HF_REPO = "DuarteBarbosa/deep-image-orientation-detection"
HF_FILENAME = "orientation_model_v2_0.9882.onnx"
IMAGE_SIZE = 384
RESIZE_SIZE = IMAGE_SIZE + 32
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BATCH_SIZE = 32
UPRIGHT_CLASS = 0
"""Class indices from DuarteBarbosa/deep-image-orientation-detection:
0 = 0°, 1 = 90° CW, 2 = 180°, 3 = 90° CCW."""


def preprocess(path: Path) -> np.ndarray | None:
    """Decode and preprocess one image to `(3, 384, 384)` float32, or None if undecodable."""
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image = image.resize((RESIZE_SIZE, RESIZE_SIZE), Image.Resampling.BILINEAR)
            margin = (RESIZE_SIZE - IMAGE_SIZE) // 2
            image = image.crop((margin, margin, margin + IMAGE_SIZE, margin + IMAGE_SIZE))
            array = np.asarray(image, dtype=np.float32) / 255.0
    except OSError:
        return None
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))


class DeepImageOrientationChecker(Checker):
    """DuarteBarbosa's EfficientNetV2 4-way orientation classifier (`orientation_model_v2_0.9882`),
    run via ONNX Runtime on CPU. Flags images predicted as non-upright (90°, 180°, or 270°)."""

    name = "deep-image-orientation"

    def find_misoriented(self, images_dir: Path) -> Images:
        import onnxruntime as ort  # noqa: PLC0415
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        model_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME)
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            model_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        input_name = session.get_inputs()[0].name

        paths = sorted(
            path
            for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        flipped: Images = set()
        skipped = 0
        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            batch_paths: list[Path] = []
            batch_arrays: list[np.ndarray] = []
            for path, array in zip(paths, pool.map(preprocess, paths), strict=True):
                if array is None:
                    skipped += 1
                    continue
                batch_paths.append(path)
                batch_arrays.append(array)
                if len(batch_arrays) == BATCH_SIZE:
                    self._score_batch(session, input_name, batch_paths, batch_arrays, flipped)
                    batch_paths.clear()
                    batch_arrays.clear()
            if batch_arrays:
                self._score_batch(session, input_name, batch_paths, batch_arrays, flipped)
        if skipped:
            logger.warning(f"{self.name} skipped {skipped} undecodable images")
        return flipped

    @staticmethod
    def _score_batch(
        session: object,
        input_name: str,
        paths: list[Path],
        arrays: list[np.ndarray],
        flipped: Images,
    ) -> None:
        logits = session.run(None, {input_name: np.stack(arrays)})[0]
        predictions = np.argmax(logits, axis=1)
        for path, pred in zip(paths, predictions, strict=True):
            if int(pred) != UPRIGHT_CLASS:
                flipped.add(path.resolve())
