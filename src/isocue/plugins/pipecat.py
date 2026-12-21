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

`emit_perception=True` also speaks Pipecat's expressive-conversation protocol, an Alpha API that Pipecat may change
between releases; place the processor after STT (which passes audio on) and before the user aggregator, where
Pipecat's own perception readers sit. Each final `TranscriptionFrame` then carries the signals `laughter` and
`filler`: the highest `laugh_prob` and `filler_prob` of its user's audio since that user's previous final
transcription, rounded to 2 decimals and merged into any reading the frame already carries. A window without audio
adds nothing, and `StartFrame`, `EndFrame` and `CancelFrame` clear every window. The signals are declared in a
`PerceptionMetadataFrame` after the `StartFrame`, together with any earlier producer's, and the LLM reads them under
`PipelineParams(enable_expressive_conversation=True)`. Word stress stays on the `BehaviorStreamFrame`s only: a
turn's peak emphasis says little without word timing, and an LLM would read a `stress` signal as psychological
stress. These probabilities are uncalibrated until Isocue's evaluation publishes operating points.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from isocue.stream import StreamEvent, TrackId
from isocue.voice_rcs import WEIGHTS, VoiceRCS, load_session
from isocue.weights import WeightSpec

try:
    from pipecat.frames.frames import CancelFrame, EndFrame, InputAudioRawFrame, StartFrame, SystemFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
except ImportError as exc:  # the base install stays free of agent frameworks
    raise ImportError('isocue.plugins.pipecat needs Pipecat: pip install "isocue[pipecat]"') from exc

PERCEPTION_SIGNALS = (  # (Pipecat signal, isocue-voice-rcs head, description declared for the LLM)
    ("laughter", "laugh", "Highest probability (0 to 1) that the user laughed, quiet or overlapping laughter included, "
     "since their previous transcription"),
    ("filler", "filler", "Highest probability (0 to 1) that the user said a filler such as uh or um since their "
     "previous transcription"),
)  # fmt: skip


@dataclass
class BehaviorStreamFrame(SystemFrame):
    """`tables@1` events an Isocue producer read from the user's audio (`StreamEvent.to_dict()` is JSON-ready)."""

    events: list[StreamEvent]


def _expressive_api() -> SimpleNamespace:
    """Pipecat's expressive-conversation API (Alpha), imported only when perception is asked for."""
    try:
        from pipecat.expressive.perception import (
            PerceptionCapabilities,
            PerceptionSignal,
            PerceptionTerm,
            merge_perception,
        )
        from pipecat.frames.frames import PerceptionMetadataFrame, TranscriptionFrame
    except ImportError as exc:
        raise ImportError("emit_perception needs Pipecat's expressive conversation API (pipecat-ai >= 1.19)") from exc
    return SimpleNamespace(
        capabilities=PerceptionCapabilities,
        signal=PerceptionSignal,
        term=PerceptionTerm,
        merge=merge_perception,
        metadata=PerceptionMetadataFrame,
        transcription=TranscriptionFrame,
    )


class VoiceRCSProcessor(FrameProcessor):
    """Pass-through processor reading the user's audio with `isocue-voice-rcs`.

    `session` shares a loaded ONNX session (`isocue.voice_rcs.load_session()`); by default the pinned `weights` are
    loaded, SHA-256 verified, when the processor is built. `on_events` (sync or async) receives each frame's events;
    `push_events=False` keeps them out of the pipeline. `emit_perception=True` adds turn-level `laughter` and
    `filler` readings to final transcriptions (module docstring; Pipecat Alpha API, uncalibrated probabilities).
    A frame the model cannot read raises (Pipecat reports it as an `ErrorFrame`) after its stream restarts from
    fresh state on the same clock.
    """

    def __init__(
        self,
        *,
        session: Any = None,
        weights: str | WeightSpec = WEIGHTS,
        on_events: Callable[[list[StreamEvent]], Any] | None = None,
        push_events: bool = True,
        emit_perception: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._session = session if session is not None else load_session(weights)
        self._on_events = on_events
        self._push_events = push_events
        self._streams: dict[TrackId, VoiceRCS] = {}
        self._expressive: SimpleNamespace | None = None
        self._signals: tuple[tuple[str, str, str], ...] = ()  # (signal, row column, description)
        self._peaks: dict[TrackId, dict[str, float]] = {}  # per user: each signal's highest value in the window
        self._declared_before: Any = None  # an earlier producer's PerceptionCapabilities
        if emit_perception:
            self._expressive = _expressive_api()
            heads = VoiceRCS(self._session).heads  # a file off the contract fails here, not mid-call
            self._signals = tuple((s, f"{h}_prob", text) for s, h, text in PERCEPTION_SIGNALS if h in heads)

    async def process_frame(self, frame: Any, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        api = self._expressive
        if api is not None and direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, api.metadata):  # an earlier producer's signals, declared again together with ours
                self._declared_before = frame.perception
                await self._declare()
                return
            if isinstance(frame, api.transcription):  # final only: interim and eager transcriptions are siblings
                self._attach(frame)
        await self.push_frame(frame, direction)
        if isinstance(frame, (StartFrame, EndFrame, CancelFrame)):
            self._streams.clear()
            self._peaks.clear()
            if api is not None and isinstance(frame, StartFrame):
                await self._declare()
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
        if self._signals:
            peaks = self._peaks.setdefault(user, {})
            for signal, column, _ in self._signals:
                peaks[signal] = max(peaks.get(signal, 0.0), *(row[column] for row in rows))
        events = [StreamEvent(stream.producer_id, "steps", row) for row in rows]
        if self._on_events is not None and inspect.isawaitable(result := self._on_events(events)):
            await result
        if self._push_events:
            await self.push_frame(BehaviorStreamFrame(events=events), FrameDirection.DOWNSTREAM)

    def _attach(self, frame: Any) -> None:
        """Merge the user's window into a final transcription's reading, then start their next window."""
        peaks = self._peaks.pop(getattr(frame, "user_id", "") or 0, None)
        if peaks:
            reading = [self._expressive.signal(signal, value=round(peak, 2)) for signal, peak in peaks.items()]
            frame.perception = self._expressive.merge(frame.perception, reading)

    async def _declare(self) -> None:
        """Push the signals transcriptions can carry: an earlier producer's first, then ours (Pipecat's order)."""
        api = self._expressive
        own = api.capabilities([api.term(signal, text) for signal, _, text in self._signals])
        declared = self._declared_before.merge(own) if self._declared_before else own
        if declared.signals:
            await self.push_frame(api.metadata(service_name=self.name, perception=declared))
