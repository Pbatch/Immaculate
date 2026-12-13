from pathlib import Path

from benchmark_datasets.base_dataset import (
    Dataset,
    GroundTruth,
    extract,
    fetch,
    group_pairs,
    link_or_copy,
)
from PIL import Image, ImageOps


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


class CopydaysFlipped(Dataset):
    """The 157 original INRIA Copydays holiday photos, each upright and vertically flipped
    (314 images, 157 flipped)."""

    key = "copydays-flipped"
    name = "INRIA Copydays (upright + vertically flipped)"

    def build(self, images_dir: Path, data_dir: Path) -> None:
        source_dir = Copydays().prepare(data_dir)
        for source in sorted(source_dir.glob("*00.jpg")):
            link_or_copy(source, images_dir / f"{source.stem}_upright.jpg")
            with Image.open(source) as opened:
                flipped = ImageOps.flip(ImageOps.exif_transpose(opened).convert("RGB"))
                flipped.save(images_dir / f"{source.stem}_vflip.jpg", quality=95)

    def image_ground_truth(self, images_dir: Path, check: str) -> set[Path] | None:
        if check != "vertically_flipped":
            return None
        return {path.resolve() for path in images_dir.glob("*_vflip.jpg")}
