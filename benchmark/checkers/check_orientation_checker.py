from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from checkers.base_checker import IMAGE_EXTENSIONS, Checker, Images
from loguru import logger
from PIL import Image, ImageOps

MODEL_NAME = "swsl_resnext50_32x4d"
IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BATCH_SIZE = 32
UPRIGHT_CLASS = 0
"""Class indices from check_orientation/dataloaders.py: np.rot90(image, k) for k in 0..3."""


def preprocess(path: Path) -> np.ndarray | None:
    """Decode and preprocess one image to `(3, 224, 224)` float32, or None if undecodable."""
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0
    except OSError:
        return None
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))


class CheckOrientationChecker(Checker):
    """ternaus's `check-orientation` (`swsl_resnext50_32x4d` 4-way rotation classifier) on CPU.
    Flags images predicted as non-upright (90°, 180°, or 270°)."""

    name = "check-orientation"

    def find_misoriented(self, images_dir: Path) -> Images:
        import torch  # noqa: PLC0415
        from check_orientation.pre_trained_models import create_model  # noqa: PLC0415

        torch.set_num_threads(self.threads)
        model = create_model(MODEL_NAME)
        model.eval()

        paths = sorted(
            path
            for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        flipped: Images = set()
        skipped = 0
        with torch.inference_mode(), ThreadPoolExecutor(max_workers=self.threads) as pool:
            batch_paths: list[Path] = []
            batch_arrays: list[np.ndarray] = []
            for path, array in zip(paths, pool.map(preprocess, paths), strict=True):
                if array is None:
                    skipped += 1
                    continue
                batch_paths.append(path)
                batch_arrays.append(array)
                if len(batch_arrays) == BATCH_SIZE:
                    self._score_batch(model, batch_paths, batch_arrays, flipped)
                    batch_paths.clear()
                    batch_arrays.clear()
            if batch_arrays:
                self._score_batch(model, batch_paths, batch_arrays, flipped)
        if skipped:
            logger.warning(f"{self.name} skipped {skipped} undecodable images")
        return flipped

    @staticmethod
    def _score_batch(
        model: object,
        paths: list[Path],
        arrays: list[np.ndarray],
        flipped: Images,
    ) -> None:
        import torch  # noqa: PLC0415

        batch = torch.from_numpy(np.stack(arrays))
        probs = model(batch)
        predictions = torch.argmax(probs, dim=1).tolist()
        for path, pred in zip(paths, predictions, strict=True):
            if pred != UPRIGHT_CLASS:
                flipped.add(path.resolve())
