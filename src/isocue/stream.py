"""In-memory BehaviorStream (`tables@1`) vocabularies, column specs, unread spans and live stream events.

Rows are plain JSON-ready dicts keyed by column name (the same row schema batch writers persist), so live
plugins and batch pipelines share one row format with zero disk I/O. The vocabularies mirror
`behavior-stream-header.v1.schema.json` exactly (order included).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SCHEMA = "tables@1"
TABLE_SHAPES = ("frames", "steps", "spans", "once")
EVENT_TABLES = (*TABLE_SHAPES, "unread")
COLUMN_KINDS = ("number", "whole", "flag", "label", "text", "points", "region", "vector")
UNITS = (
    "us", "ms", "s", "deg", "rad", "rad/s", "hz", "db",
    "px_norm", "prob", "z_score", "ratio", "count", "enum", "utf8", "unitless",
)  # fmt: skip
UNREAD_REASONS = (
    # video / face
    "NO_FACE", "MULTI_FACE_AMBIGUOUS", "OCCLUDED_EYES", "OCCLUDED_MOUTH", "TOO_SMALL", "EXTREME_POSE",
    "SHOT_CUT", "CORRUPT_GOP", "NO_VIDEO_TRACK",
    # audio
    "SILENCE", "MUSIC_NOISE", "CROSSTALK_OVERLAP", "CLIPPED_AUDIO", "NO_AUDIO_TRACK",
    # general
    "LOW_SIGNAL", "OUT_OF_SCOPE", "UNREVIEWED",
)  # fmt: skip
RESET_REASONS = ("session_start", "shot_cut", "track_change", "gap_gt_500ms", "topic_reset")

TrackId = int | str


@dataclass(frozen=True)
class Column:
    """One `tables@1` column declaration (`name`, `kind`, `unit`, optional `dim`/`bounds`/`backing_score_column`)."""

    name: str
    kind: str
    unit: str
    dim: int | None = None
    bounds: tuple[float, float] | None = None
    backing_score_column: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("column name must be non-empty")
        if self.kind not in COLUMN_KINDS:
            raise ValueError(f"column '{self.name}': unknown kind '{self.kind}' (expected one of {COLUMN_KINDS})")
        if self.unit not in UNITS:
            raise ValueError(f"column '{self.name}': unknown unit '{self.unit}' (expected one of {UNITS})")
        if self.kind == "flag" and not self.backing_score_column:
            raise ValueError(f"flag column '{self.name}' needs a backing_score_column (continuous score beside every cut)")
        if self.dim is not None and (type(self.dim) is not int or self.dim < 1):
            raise ValueError(f"column '{self.name}': dim must be an int >= 1")
        if self.bounds is not None:
            if len(self.bounds) != 2 or not all(math.isfinite(b) for b in self.bounds) or self.bounds[0] > self.bounds[1]:
                raise ValueError(f"column '{self.name}': bounds must be finite (low, high) with low <= high")

    def to_dict(self) -> dict[str, Any]:
        """Header-ready column object (optional keys omitted when unset)."""
        out: dict[str, Any] = {"name": self.name, "kind": self.kind, "unit": self.unit}
        if self.dim is not None:
            out["dim"] = self.dim
        if self.bounds is not None:
            out["bounds"] = [float(self.bounds[0]), float(self.bounds[1])]
        if self.backing_score_column is not None:
            out["backing_score_column"] = self.backing_score_column
        return out


@dataclass(frozen=True)
class UnreadSpan:
    """Half-open `[start_us, end_us)` interval a producer could not read, with a closed-vocabulary reason.

    `target_column=None` means every column of `modality` on `track_id` is unreadable; a column name scopes it.
    """

    start_us: int
    end_us: int
    reason: str
    modality: str
    track_id: TrackId = 0
    target_column: str | None = None

    def __post_init__(self) -> None:
        if type(self.start_us) is not int or type(self.end_us) is not int:  # JSON-safe: no bool/float/numpy scalars
            raise TypeError(f"span bounds must be Python ints on the pts_us clock, got {self.start_us!r}, {self.end_us!r}")
        if not (isinstance(self.track_id, str) or type(self.track_id) is int):
            raise TypeError(f"track_id must be a Python int or str, got {self.track_id!r}")
        if not (0 <= self.start_us < self.end_us):
            raise ValueError(f"invalid half-open span [{self.start_us}, {self.end_us})")
        if self.reason not in UNREAD_REASONS:
            raise ValueError(f"unknown unread reason '{self.reason}'")
        if not self.modality:
            raise ValueError("unread span needs a modality (e.g. 'audio' or 'video')")

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_us": self.start_us,
            "end_us": self.end_us,
            "reason": self.reason,
            "modality": self.modality,
            "track_id": self.track_id,
            "target_column": self.target_column,
        }


@dataclass(frozen=True)
class StreamEvent:
    """One live `tables@1` event: a row of `table` (or an unread span when `table == "unread"`) from a producer."""

    producer_id: str
    table: str
    row: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.table not in EVENT_TABLES:
            raise ValueError(f"unknown event table '{self.table}' (expected one of {EVENT_TABLES})")

    @classmethod
    def unread(cls, producer_id: str, span: UnreadSpan) -> StreamEvent:
        return cls(producer_id, "unread", span.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {"producer_id": self.producer_id, "table": self.table, "row": dict(self.row)}
