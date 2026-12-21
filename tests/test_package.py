"""Packaging invariants: single version source, lazy ONNX Runtime import, zero PyTorch, optional agent frameworks."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys

from packaging.requirements import Requirement

import isocue


def test_version_matches_installed_metadata() -> None:
    assert isocue.__version__ == importlib.metadata.version("isocue")


def test_public_modules_import_without_onnxruntime_torch_or_agent_frameworks() -> None:
    code = (
        "import sys, isocue.audio, isocue.weights, isocue.stream, isocue.cli_lane0, isocue.resample, "
        "isocue.voice_rcs, isocue.plugins, isocue.plugins.livekit; "
        "heavy = ('onnxruntime', 'onnx', 'torch', 'torchaudio', 'livekit', 'pipecat'); "
        "print(sorted(m for m in heavy if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_framework_extras_are_declared_but_never_required() -> None:
    requires = [Requirement(r) for r in importlib.metadata.requires("isocue") or []]
    base = sorted(r.name for r in requires if r.marker is None)
    extras = {
        e: r.name for r in requires if r.marker for e in ("livekit", "pipecat") if r.marker.evaluate({"extra": e})
    }
    assert base == ["numpy", "onnxruntime"] and extras == {"livekit": "livekit", "pipecat": "pipecat-ai"}
