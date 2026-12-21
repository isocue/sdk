"""Pipecat plugin (`pip install "isocue[pipecat]"`): `isocue-voice-rcs` events from the user's audio, zero disk I/O.

    from isocue.plugins.pipecat import VoiceRCSProcessor

    rcs = VoiceRCSProcessor(on_events=print)  # optional callback; the events also flow downstream as frames
    pipeline = Pipeline([transport.input(), rcs, stt, user_aggregator, llm, tts, transport.output()])

Every frame passes through unchanged, before anything is read from it. Each `InputAudioRawFrame` (int16 LE,
interleaved, at any rate) is mixed to mono, resampled to the model's rate and read, one stream per
`UserAudioRawFrame.user_id` (`track_id`). A frame's events follow it downstream in a `BehaviorStreamFrame`, a
`SystemFrame` like Pipecat's own VAD and perception frames: it stays behind its audio and survives interruptions.
A `StartFrame` starts fresh streams and `EndFrame`/`CancelFrame` drop them. Rows are stamped on each user's sample
clock from their first frame (input frames carry no timestamps). Written against pipecat-ai 1.19.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from isocue.stream import StreamEvent, TrackId
from isocue.voice_rcs import WEIGHTS, VoiceRCS, load_session
from isocue.weights import WeightSpec

try:
    from pipecat.frames.frames import CancelFrame, EndFrame, InputAudioRawFrame, StartFrame, SystemFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
except ImportError as exc:  # the base install stays free of agent frameworks
    raise ImportError('isocue.plugins.pipecat needs Pipecat: pip install "isocue[pipecat]"') from exc


@dataclass
class BehaviorStreamFrame(SystemFrame):
    """`tables@1` events an Isocue producer read from the user's audio (`StreamEvent.to_dict()` is JSON-ready)."""

    events: list[StreamEvent]


class VoiceRCSProcessor(FrameProcessor):
    """Pass-through processor reading the user's audio with `isocue-voice-rcs`.

    `session` shares a loaded ONNX session (`isocue.voice_rcs.load_session()`); by default the pinned `weights` are
    loaded, SHA-256 verified, when the processor is built. `on_events` (sync or async) receives each frame's events;
    `push_events=False` keeps them out of the pipeline. A frame the model cannot read raises (Pipecat reports it as
    an `ErrorFrame`) after its stream restarts from fresh state on the same clock.
    """

    def __init__(
        self,
        *,
        session: Any = None,
        weights: str | WeightSpec = WEIGHTS,
        on_events: Callable[[list[StreamEvent]], Any] | None = None,
        push_events: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._session = session if session is not None else load_session(weights)
        self._on_events = on_events
        self._push_events = push_events
        self._streams: dict[TrackId, VoiceRCS] = {}

    async def process_frame(self, frame: Any, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, (StartFrame, EndFrame, CancelFrame)):
            self._streams.clear()
        elif isinstance(frame, InputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            await self._read(frame)

    async def _read(self, frame: Any) -> None:
        user: TrackId = getattr(frame, "user_id", "") or 0
        stream = self._streams.get(user)
        if stream is None:
            stream = self._streams[user] = VoiceRCS(self._session, track_id=user)
        try:
            rows = stream.push(frame.audio, sample_rate=frame.sample_rate, num_channels=frame.num_channels)
        except Exception:
            stream.reset(stream.clock_us)
            raise
        if not rows:
            return
        events = [StreamEvent(stream.producer_id, "steps", row) for row in rows]
        if self._on_events is not None and inspect.isawaitable(result := self._on_events(events)):
            await result
        if self._push_events:
            await self.push_frame(BehaviorStreamFrame(events=events), FrameDirection.DOWNSTREAM)
