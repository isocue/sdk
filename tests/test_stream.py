"""isocue.stream: closed vocabularies, column/unread/event validation, and lockstep with the @isocue/stream npm types."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from isocue.audio import COLUMNS
from isocue.stream import (
    COLUMN_KINDS,
    EVENT_TABLES,
    RESET_REASONS,
    TABLE_SHAPES,
    UNITS,
    UNREAD_REASONS,
    Column,
    StreamEvent,
    UnreadSpan,
)

SDK_ROOT = Path(__file__).resolve().parents[1]
TS_INDEX = SDK_ROOT / "js" / "src" / "index.ts"
TS_UNSCOPED_DIR = SDK_ROOT / "js-unscoped"


def test_vocabularies_are_closed_and_unique() -> None:
    for vocab, size in ((UNREAD_REASONS, 17), (COLUMN_KINDS, 8), (UNITS, 16), (TABLE_SHAPES, 4), (RESET_REASONS, 5)):
        assert len(vocab) == size == len(set(vocab))
    assert {"SILENCE", "NO_AUDIO_TRACK", "SHOT_CUT", "UNREVIEWED"} <= set(UNREAD_REASONS)
    assert EVENT_TABLES == (*TABLE_SHAPES, "unread")


@pytest.mark.skipif(not TS_INDEX.exists(), reason="npm types live in the repository, not in the sdist")
def test_python_and_typescript_vocabularies_match_exactly() -> None:
    source = TS_INDEX.read_text(encoding="utf-8")
    for name, vocab in (
        ("TABLE_SHAPES", TABLE_SHAPES),
        ("COLUMN_KINDS", COLUMN_KINDS),
        ("UNITS", UNITS),
        ("UNREAD_REASONS", UNREAD_REASONS),
    ):
        match = re.search(rf"export const {name} = \[(.*?)\] as const;", source, re.S)
        assert match, f"{name} missing from js/src/index.ts"
        assert tuple(re.findall(r'"([^"]+)"', match.group(1))) == vocab, name
    assert 'export const SCHEMA = "tables@1" as const;' in source
    row_type = re.search(r"export interface VoiceAcousticsRow extends StepRow \{(.*?)\}", source, re.S)
    assert row_type, "VoiceAcousticsRow missing from js/src/index.ts"
    names = [c.name for c in COLUMNS]
    assert re.findall(r"^\s*(\w+)\??:", row_type.group(1), re.M) == [*names[:2], "track_id", *names[2:]]


@pytest.mark.skipif(not TS_UNSCOPED_DIR.exists(), reason="npm packages live in the repository, not in the sdist")
def test_unscoped_npm_umbrella_reexports_stream_without_duplication() -> None:
    assert (TS_UNSCOPED_DIR / "src" / "index.ts").read_text(encoding="utf-8").strip() == 'export * from "@isocue/stream";'
    assert (TS_UNSCOPED_DIR / "LICENSE").read_bytes() == (SDK_ROOT / "LICENSE").read_bytes()
    stream_pkg = json.loads((SDK_ROOT / "js" / "package.json").read_text(encoding="utf-8"))
    pkg = json.loads((TS_UNSCOPED_DIR / "package.json").read_text(encoding="utf-8"))
    assert pkg["name"] == "isocue"
    assert pkg["version"] == stream_pkg["version"]
    assert pkg["license"] == "Apache-2.0"
    assert pkg["type"] == "module"
    assert pkg["sideEffects"] is False
    assert pkg["dependencies"] == {"@isocue/stream": f"^{stream_pkg['version']}"}
    assert pkg["exports"] == {".": {"types": "./dist/index.d.ts", "default": "./dist/index.js"}}
    assert pkg["main"] == "./dist/index.js" and pkg["types"] == "./dist/index.d.ts"
    assert pkg["files"] == ["dist"]


def test_column_validation_and_header_dict() -> None:
    col = Column("f0_hz", "number", "hz", bounds=(60, 615))
    assert col.to_dict() == {"name": "f0_hz", "kind": "number", "unit": "hz", "bounds": [60.0, 615.0]}
    assert Column("emb", "vector", "unitless", dim=8).to_dict()["dim"] == 8
    with pytest.raises(ValueError, match="backing_score_column"):
        Column("voiced", "flag", "unitless")
    with pytest.raises(ValueError, match="unknown unit"):
        Column("x", "number", "furlong")
    with pytest.raises(ValueError, match="unknown kind"):
        Column("x", "float", "hz")
    for bounds in ((0.0, float("nan")), (1.0, 0.0)):
        with pytest.raises(ValueError, match="bounds"):
            Column("x", "number", "ratio", bounds=bounds)


def test_unread_span_is_half_open_closed_vocab_and_event_ready() -> None:
    span = UnreadSpan(0, 500_000, "SILENCE", "audio", track_id=1, target_column="f0_hz")
    assert span.to_dict() == {
        "start_us": 0,
        "end_us": 500_000,
        "reason": "SILENCE",
        "modality": "audio",
        "track_id": 1,
        "target_column": "f0_hz",
    }
    for bad in ((5, 5, "SILENCE", "audio"), (-1, 5, "SILENCE", "audio"), (0, 5, "QUIET", "audio"), (0, 5, "SILENCE", "")):
        with pytest.raises(ValueError):
            UnreadSpan(*bad)
    for start, track in ((0.0, 0), (True, 0), (np.int64(0), 0), (0, 1.5)):  # JSON-safe Python ints only
        with pytest.raises(TypeError):
            UnreadSpan(start, 5, "SILENCE", "audio", track_id=track)
    event = StreamEvent.unread("voice.acoustics.v1", span)
    assert event.to_dict() == {"producer_id": "voice.acoustics.v1", "table": "unread", "row": span.to_dict()}
    assert StreamEvent("voice.acoustics.v1", "steps", {"pts_us": 10_000}).to_dict()["row"] == {"pts_us": 10_000}
    with pytest.raises(ValueError, match="unknown event table"):
        StreamEvent("voice.acoustics.v1", "rows", {})
