"""SHA-256-pinned model weights: R2 mirror + Hugging Face Hub download into ~/.cache/isocue, verified fail-closed.

Weights never ship inside the wheel or the Git repository. `fetch()` returns a local path only after the file's
byte size and SHA-256 match the pin in `REGISTRY`; anything else raises and nothing unverified is ever cached.
Set `ISOCUE_WEIGHTS_DIR` to run fully offline from a directory holding `<filename>` (or `<sha256>/<filename>`):
in that mode the network is never touched. The managed cache honors `XDG_CACHE_HOME` (default `~/.cache`).
"""

from __future__ import annotations

import hashlib
import http.client
import os
import re
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from isocue import __version__

HF_BASE = "https://huggingface.co"
R2_BASE = "https://media.isocue.com/weights"
_CHUNK_BYTES = 1 << 20
_urlopen = urllib.request.urlopen  # single network seam (tests replace it with an in-memory fake)


class WeightsError(RuntimeError):
    """No verified weight file could be returned."""


class WeightsIntegrityError(WeightsError):
    """A file's size or SHA-256 differs from its pin: rejected, never loaded and never cached."""


class WeightsUnavailableError(WeightsError):
    """No verified copy exists locally (offline mode) or no source could serve one."""


@dataclass(frozen=True)
class WeightSpec:
    """A pinned weight file: content identity (`sha256`, `size`) plus where to fetch it."""

    filename: str
    sha256: str
    size: int
    license: str
    hf_repo: str
    revision: str
    upstream_url: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError(f"sha256 pin must be 64 lowercase hex chars, got {self.sha256!r}")
        if self.size <= 0:
            raise ValueError(f"size pin must be positive, got {self.size}")
        if self.filename in {"", ".", ".."} or Path(self.filename).name != self.filename:
            raise ValueError(f"filename must be a bare file name, got {self.filename!r}")

    @property
    def urls(self) -> tuple[str, ...]:
        """Download order: R2 read-through mirror (HF layout), Hugging Face Hub, then the original publisher."""
        mirrored = (
            f"{R2_BASE}/{self.hf_repo}/{self.revision}/{self.filename}",
            f"{HF_BASE}/{self.hf_repo}/resolve/{self.revision}/{self.filename}",
        )
        return mirrored + ((self.upstream_url,) if self.upstream_url else ())


REGISTRY: MappingProxyType[str, WeightSpec] = MappingProxyType(
    {
        # Silero VAD v5.1.2 (MIT, third-party permissive), byte-identical to the publisher's tagged release.
        "silero_vad_v5": WeightSpec(
            filename="silero_vad.onnx",
            sha256="2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
            size=2_327_524,
            license="MIT",
            hf_repo="isocue/silero-vad",
            revision="v5.1.2",
            upstream_url="https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx",
        ),
    }
)


def cache_root() -> Path:
    """Managed cache root: `$XDG_CACHE_HOME/isocue`, default `~/.cache/isocue`."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "isocue"


def verify(path: str | os.PathLike[str], spec: WeightSpec) -> None:
    """Raise `WeightsIntegrityError` unless `path` holds exactly the pinned bytes (size, then SHA-256)."""
    size = os.path.getsize(path)
    if size != spec.size:
        raise WeightsIntegrityError(f"{path}: {size} bytes, pinned {spec.size}")
    with open(path, "rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if digest != spec.sha256:
        raise WeightsIntegrityError(f"{path}: sha256 {digest}, pinned {spec.sha256}")


def fetch(weights: str | WeightSpec, *, timeout: float = 30.0) -> Path:
    """Local path of a verified weight file (registry key or spec): offline dir, managed cache, or download."""
    spec = weights if isinstance(weights, WeightSpec) else _lookup(weights)
    offline = os.environ.get("ISOCUE_WEIGHTS_DIR")
    if offline:
        for candidate in (Path(offline) / spec.sha256 / spec.filename, Path(offline) / spec.filename):
            if candidate.is_file():
                verify(candidate, spec)
                return candidate
        raise WeightsUnavailableError(
            f"ISOCUE_WEIGHTS_DIR={offline} (offline mode) has no {spec.filename}; "
            f"place the file with sha256={spec.sha256} there (source: {spec.urls[-1]})"
        )

    target = cache_root() / "weights" / spec.sha256 / spec.filename
    if target.is_file():
        try:
            verify(target, spec)
            return target
        except WeightsIntegrityError:
            target.unlink(missing_ok=True)  # corrupted cache entry (maybe cleaned concurrently): re-download below
    target.parent.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    tampered = False
    for url in spec.urls:
        try:
            _download(url, target, spec, timeout)
            return target
        except WeightsIntegrityError as exc:
            tampered = True
            failures.append(f"{url}: {exc}")
        except (OSError, ValueError, http.client.HTTPException) as exc:  # URLError/HTTPError/timeouts are OSError
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()  # release the error response's connection before trying the next mirror
            failures.append(f"{url}: {exc}")
    error = WeightsIntegrityError if tampered else WeightsUnavailableError
    raise error(f"no verified copy of {spec.filename} (sha256={spec.sha256}):\n  " + "\n  ".join(failures))


def onnx_session(weights: str | WeightSpec, *, threads: int = 1) -> Any:
    """CPU ONNX Runtime session over verified weights (single-threaded by default for stable latency).

    The session is built from the exact bytes that were hashed, so the file cannot change between check and load.
    """
    spec = weights if isinstance(weights, WeightSpec) else _lookup(weights)
    model = fetch(spec).read_bytes()
    if len(model) != spec.size or hashlib.sha256(model).hexdigest() != spec.sha256:
        raise WeightsIntegrityError(f"{spec.filename} changed after verification; refusing to load it")
    import onnxruntime as ort  # lazy: `import isocue.weights` stays light

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def _lookup(name: str) -> WeightSpec:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown weights '{name}' (known: {sorted(REGISTRY)})") from None


def _download(url: str, target: Path, spec: WeightSpec, timeout: float) -> None:
    """Stream `url` into a temp file beside `target`, hashing on the fly; atomically publish only verified bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": f"isocue/{__version__}"})
    fd, tmp = tempfile.mkstemp(prefix=f".{spec.filename}.", suffix=".part", dir=target.parent)
    try:
        digest, size = hashlib.sha256(), 0
        with os.fdopen(fd, "wb") as out, _urlopen(request, timeout=timeout) as response:
            while chunk := response.read(_CHUNK_BYTES):
                size += len(chunk)
                if size > spec.size:
                    raise WeightsIntegrityError(f"response exceeds the pinned {spec.size} bytes")
                digest.update(chunk)
                out.write(chunk)
        if size != spec.size or digest.hexdigest() != spec.sha256:
            raise WeightsIntegrityError(f"got {size} bytes with sha256 {digest.hexdigest()}, pinned {spec.size} / {spec.sha256}")
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
