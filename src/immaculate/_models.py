"""On-demand model resolution and Hugging Face Hub downloading for ONNX-backed checks."""

import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HF_ENDPOINT = "https://huggingface.co"
CHUNK_SIZE = 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class ModelSpec:
    """An ONNX model hosted on Hugging Face Hub, pinned to an immutable commit and SHA-256."""

    repo_id: str
    filename: str
    revision: str | None
    sha256: str | None

    @property
    def cache_filename(self) -> str:
        """Versioned filename in the local cache so updated models never collide."""
        if self.sha256 is None:
            return self.filename
        path = Path(self.filename)
        return f"{path.stem}-{self.sha256[:12]}{path.suffix}"

    def download_url(self) -> str:
        """Direct HTTPS URL to this pinned model file on Hugging Face Hub."""
        if self.revision is None:
            message = f"{self.repo_id}/{self.filename} has no published revision yet"
            raise FileNotFoundError(message)
        endpoint = os.environ.get("HF_ENDPOINT", DEFAULT_HF_ENDPOINT).rstrip("/")
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme not in {"https", "http"} or not parsed.netloc:
            message = f"Invalid HF_ENDPOINT {endpoint!r}: expected an http(s) URL"
            raise ValueError(message)
        return f"{endpoint}/{self.repo_id}/resolve/{self.revision}/{self.filename}"


MODELS: dict[str, ModelSpec] = {
    "sscd": ModelSpec(
        repo_id="PBatch23888/immaculate-duplication",
        filename="sscd.onnx",
        revision="8344f5a5aef42850d279df6adcacbbac131f31b5",
        sha256="95a0077bc1f0111e895b91d5297287ae3eac2b0b7419ce54140844fee3397317",
    ),
    "sscd_distilled": ModelSpec(
        repo_id="PBatch23888/immaculate-duplication",
        filename="sscd_distilled.onnx",
        revision="8344f5a5aef42850d279df6adcacbbac131f31b5",
        sha256="71f038e1986e0551d69e3ef49a39f5c0b68070ab1d73a1824eaff3657daedfde",
    ),
    "orientation": ModelSpec(
        repo_id="PBatch23888/immaculate-orientation",
        filename="orientation.onnx",
        revision="28cc0ac404056ba3fa1e49a2b5b33a9234bb21fc",
        sha256="e892709a58f707fdb090be19d9eaff7521abf6f6f14623c37d887408f9932ea9",
    ),
}
"""Registry of ONNX models, keyed by check/method name."""


def cache_dir() -> Path:
    """Directory where Immaculate caches downloaded ONNX models."""
    override = os.environ.get("IMMACULATE_CACHE_DIR")
    if override:
        return Path(override) / "models"
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / ".cache"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "immaculate" / "models"


def _packaged_model(name: str) -> Path | None:
    """Return the model path from `immaculate-onnx` if that package is installed and has it."""
    try:
        import immaculate_onnx  # noqa: PLC0415 - optional legacy/offline model bundle
    except ModuleNotFoundError:
        return None
    path = immaculate_onnx.MODELS.get(name)
    return path if path is not None and path.is_file() else None


def _verify_sha256(url: str, actual: str, expected: str) -> None:
    """Raise `RuntimeError` if `actual` does not match `expected`."""
    if actual != expected:
        message = f"SHA-256 mismatch for {url}: expected {expected}, got {actual}"
        raise RuntimeError(message)


def _download_file(url: str, dest: Path, expected_sha256: str) -> Path:
    """Download `url` to `dest` atomically, verifying its SHA-256 digest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "immaculate"})  # noqa: S310
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            digest = hashlib.sha256()
            with urllib.request.urlopen(  # noqa: S310 - scheme validated in ModelSpec.download_url
                request, timeout=DOWNLOAD_TIMEOUT_SECONDS
            ) as response:
                while chunk := response.read(CHUNK_SIZE):
                    handle.write(chunk)
                    digest.update(chunk)
        _verify_sha256(url, digest.hexdigest(), expected_sha256)
        temp_path.replace(dest)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return dest


def resolve_model(name: str, feature: str) -> Path:
    """Return a local path to ONNX model `name`, downloading it from Hugging Face Hub if needed.

    Lookup order:
    1. `IMMACULATE_MODEL_DIR` environment variable (for offline / air-gapped use).
    2. Local cache (`IMMACULATE_CACHE_DIR` or the OS user cache directory).
    3. Installed `immaculate-onnx` package, if present.
    4. On-demand download from Hugging Face Hub, verified by SHA-256.
    """
    spec = MODELS[name]

    model_dir = os.environ.get("IMMACULATE_MODEL_DIR")
    if model_dir:
        local = Path(model_dir) / spec.filename
        if not local.is_file():
            message = f"ONNX model {local} for {feature} is missing (from IMMACULATE_MODEL_DIR)"
            raise FileNotFoundError(message)
        return local

    cached = cache_dir() / spec.cache_filename
    if cached.is_file():
        return cached

    packaged = _packaged_model(name)
    if packaged is not None:
        return packaged

    if spec.revision is None or spec.sha256 is None:
        message = (
            f"ONNX model for {feature} is not yet published on Hugging Face Hub "
            f"({spec.repo_id}); set IMMACULATE_MODEL_DIR to a folder containing {spec.filename}"
        )
        raise FileNotFoundError(message)

    url = spec.download_url()
    try:
        return _download_file(url, cached, spec.sha256)
    except urllib.error.URLError as err:
        message = (
            f"Failed to download ONNX model for {feature} from {url}: {err}. "
            f"For offline use, place {spec.filename} in a directory and set IMMACULATE_MODEL_DIR."
        )
        raise RuntimeError(message) from err
