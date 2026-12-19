"""Packaging invariants: single version source, lazy ONNX Runtime import, zero PyTorch."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys

import isocue


def test_version_matches_installed_metadata() -> None:
    assert isocue.__version__ == importlib.metadata.version("isocue")


def test_public_modules_import_without_onnxruntime_or_torch() -> None:
    code = (
        "import sys, isocue.audio, isocue.weights, isocue.stream, isocue.cli_lane0; "
        "print(sorted(m for m in ('onnxruntime', 'torch', 'torchaudio') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
