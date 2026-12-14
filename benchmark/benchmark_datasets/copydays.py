import json
from pathlib import Path

from benchmark_datasets.base_dataset import (
    Dataset,
    GroundTruth,
    extract,
    fetch,
    group_pairs,
)
from PIL import Image, ImageOps

PATCH_FILE = Path(__file__).parent / "patch.jsonl"
ROTATIONS: dict[int, Image.Transpose] = {
    90: Image.Transpose.ROTATE_90,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}


def _load_rotations(dataset: str) -> dict[str, int]:
    """Per-image CCW rotation fixes (in degrees) from `patch.jsonl` for `dataset`."""
    if not PATCH_FILE.is_file():
        return {}
    fixes: dict[str, int] = {}
    for line in PATCH_FILE.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("dataset") == dataset and "rotate_ccw" in entry:
            fixes[entry["image"]] = int(entry["rotate_ccw"])
    return fixes


class Copydays(Dataset):
    """INRIA Copydays: 157 holiday photos and 229 heavily edited copies of them (~280 MB).

    The edits include printing and scanning, blurring and painting over. Files are named
    `BBBBQQ.jpg`, where `BBBB` identifies the original photo and `QQ` is `00` for the
    original itself. Copydays also has JPEG and crop sets, but those are only hosted on
    INRIA's server, which no longer responds; this uses Meta's mirror of the other two.
    """

    key = "copydays"
    name = "INRIA Copydays (original + strong)"
    urls = (
        "https://dl.fbaipublicfiles.com/vissl/datasets/copydays_original.tar.gz",
        "https://dl.fbaipublicfiles.com/vissl/datasets/copydays_strong.tar.gz",
    )

    def build(self, images_dir: Path, data_dir: Path) -> None:
        for url in self.urls:
            archive = fetch(url, data_dir / self.key / url.rsplit("/", 1)[-1])
            extract(archive, images_dir)
            archive.unlink()

    def ground_truth(self, images_dir: Path) -> GroundTruth:
        return GroundTruth(group_pairs(images_dir.iterdir(), lambda path: path.stem[:4]))


class CopydaysOrientation(Dataset):
    """The 157 original INRIA Copydays holiday photos in all four orientations: upright (0°)
    and rotated 90°, 180°, and 270° clockwise (628 images, 471 misoriented)."""

    key = "copydays-orientation"
    name = "INRIA Copydays (4-way orientation)"

    def build(self, images_dir: Path, data_dir: Path) -> None:
        source_dir = Copydays().prepare(data_dir)
        rotations = _load_rotations(Copydays.key)
        for source in sorted(source_dir.glob("*00.jpg")):
            with Image.open(source) as opened:
                upright = ImageOps.exif_transpose(opened).convert("RGB")
            if (angle := rotations.get(source.name)) is not None:
                upright = upright.transpose(ROTATIONS[angle])
            upright.save(images_dir / f"{source.stem}_0.jpg", quality=95)
            upright.transpose(Image.Transpose.ROTATE_270).save(
                images_dir / f"{source.stem}_90.jpg", quality=95
            )
            upright.transpose(Image.Transpose.ROTATE_180).save(
                images_dir / f"{source.stem}_180.jpg", quality=95
            )
            upright.transpose(Image.Transpose.ROTATE_90).save(
                images_dir / f"{source.stem}_270.jpg", quality=95
            )

    def image_ground_truth(self, images_dir: Path, check: str) -> set[Path] | None:
        if check != "misoriented":
            return None
        return {
            path.resolve()
            for path in images_dir.glob("*.jpg")
            if not path.stem.endswith("_0")
        }
