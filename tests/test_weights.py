"""isocue.weights: fail-closed SHA-256 pins, mirror fallback, atomic cache and offline mode (network mocked)."""

from __future__ import annotations

import hashlib
import io
import urllib.error
from pathlib import Path

import pytest

from isocue import weights
from isocue.weights import (
    R2_BASE,
    REGISTRY,
    WeightsIntegrityError,
    WeightSpec,
    WeightsUnavailableError,
    fetch,
)

PAYLOAD = b"isocue-weights-fixture\n" * 2048
SPEC = WeightSpec(
    filename="tiny.onnx",
    sha256=hashlib.sha256(PAYLOAD).hexdigest(),
    size=len(PAYLOAD),
    license="Apache-2.0",
    hf_repo="isocue/test-weights",
    revision="v1",
    upstream_url="https://example.invalid/tiny.onnx",
)
TAMPERED = PAYLOAD[:-1] + b"!"  # same size, different SHA-256


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Isolated cache + in-memory network: `routes[url]` is bytes to serve or an exception to raise."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("ISOCUE_WEIGHTS_DIR", raising=False)
    monkeypatch.setattr(weights, "_CHUNK_BYTES", 4096)  # exercise multi-chunk streaming
    routes: dict[str, bytes | Exception] = {}
    calls: list[str] = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        assert request.get_header("User-agent", "").startswith("isocue/")
        served = routes.get(request.full_url, urllib.error.URLError("unreachable"))
        if isinstance(served, Exception):
            raise served
        return io.BytesIO(served)

    monkeypatch.setattr(weights, "_urlopen", fake_urlopen)
    return routes, calls, tmp_path / "cache"


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []


def test_download_verifies_caches_atomically_and_reuses(network) -> None:
    routes, calls, cache = network
    routes[SPEC.urls[0]] = PAYLOAD
    path = fetch(SPEC)
    assert path == cache / "isocue" / "weights" / SPEC.sha256 / "tiny.onnx"
    assert path.read_bytes() == PAYLOAD and _files(cache) == [path]  # no stray .part files
    assert fetch(SPEC) == path and calls == [SPEC.urls[0]]  # second call is served from the verified cache


def test_sha256_mismatch_is_rejected_and_never_cached(network) -> None:
    routes, calls, cache = network
    for url in SPEC.urls:
        routes[url] = TAMPERED
    with pytest.raises(WeightsIntegrityError, match="sha256"):
        fetch(SPEC)
    assert calls == list(SPEC.urls) and _files(cache) == []


def test_oversized_response_is_aborted(network) -> None:
    routes, _, cache = network
    routes[SPEC.urls[0]] = PAYLOAD + b"x" * 10_000
    with pytest.raises(WeightsIntegrityError, match="exceeds the pinned"):
        fetch(SPEC)
    assert _files(cache) == []


def test_mirror_fallback_skips_dead_and_tampered_sources(network) -> None:
    routes, calls, _ = network
    routes[SPEC.urls[0]] = urllib.error.HTTPError(SPEC.urls[0], 404, "Not Found", {}, io.BytesIO())
    routes[SPEC.urls[1]] = TAMPERED
    routes[SPEC.urls[2]] = PAYLOAD
    assert fetch(SPEC).read_bytes() == PAYLOAD and calls == list(SPEC.urls)


def test_every_source_down_is_unavailable(network) -> None:
    with pytest.raises(WeightsUnavailableError, match="unreachable"):
        fetch(SPEC)


def test_corrupted_cache_entry_is_replaced(network) -> None:
    routes, calls, cache = network
    target = cache / "isocue" / "weights" / SPEC.sha256 / "tiny.onnx"
    target.parent.mkdir(parents=True)
    target.write_bytes(TAMPERED)
    routes[SPEC.urls[0]] = PAYLOAD
    assert fetch(SPEC).read_bytes() == PAYLOAD and len(calls) == 1


def test_offline_dir_is_verified_and_never_touches_network(network, monkeypatch, tmp_path: Path) -> None:
    _, calls, _ = network
    offline = tmp_path / "offline"
    offline.mkdir()
    monkeypatch.setenv("ISOCUE_WEIGHTS_DIR", str(offline))
    with pytest.raises(WeightsUnavailableError, match="offline mode"):
        fetch(SPEC)
    (offline / "tiny.onnx").write_bytes(TAMPERED)
    with pytest.raises(WeightsIntegrityError):
        fetch(SPEC)
    (offline / "tiny.onnx").write_bytes(PAYLOAD)
    assert fetch(SPEC) == offline / "tiny.onnx"
    (offline / SPEC.sha256).mkdir()
    (offline / SPEC.sha256 / "tiny.onnx").write_bytes(PAYLOAD)  # a copied managed cache layout also works
    assert fetch(SPEC) == offline / SPEC.sha256 / "tiny.onnx"
    assert calls == []


def test_onnx_session_refuses_bytes_that_changed_after_verification(monkeypatch, tmp_path: Path) -> None:
    swapped = tmp_path / "swapped.onnx"
    swapped.write_bytes(TAMPERED)
    monkeypatch.setattr(weights, "fetch", lambda spec: swapped)  # file replaced between verify and load
    with pytest.raises(WeightsIntegrityError, match="changed after verification"):
        weights.onnx_session(SPEC)


def test_registry_pins_silero_v5_and_rejects_bad_specs() -> None:
    silero = REGISTRY["silero_vad_v5"]
    assert (silero.sha256, silero.size, silero.license) == (
        "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
        2_327_524,
        "MIT",
    )
    assert silero.urls[0].startswith(R2_BASE + "/isocue/silero-vad/v5.1.2/")
    assert silero.urls[1] == "https://huggingface.co/isocue/silero-vad/resolve/v5.1.2/silero_vad.onnx"
    assert "snakers4/silero-vad/v5.1.2/" in silero.urls[2] and all(u.startswith("https://") for u in silero.urls)
    with pytest.raises(ValueError, match="unknown weights"):
        fetch("no_such_model")
    with pytest.raises(ValueError, match="64 lowercase hex"):
        WeightSpec("a.onnx", "ABC", 1, "MIT", "isocue/x", "main")
    with pytest.raises(ValueError, match="bare file name"):
        WeightSpec("../escape.onnx", SPEC.sha256, 1, "MIT", "isocue/x", "main")
