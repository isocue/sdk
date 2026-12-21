"""LiveKit plugin (`pip install "isocue[livekit]"`): `isocue-voice-rcs` events from live audio, zero disk I/O.

    from isocue.plugins.livekit import events

    async for event in events(track):  # a subscribed rtc.RemoteAudioTrack, or any async source of frames
        print(event.to_dict())  # {"producer_id": "voice.rcs_expressive.v1", "table": "steps", "row": {...}}

In LiveKit Agents, `tap` reads the user's audio on its way to speech-to-text and passes every frame on unchanged:

    class Assistant(Agent):
        def stt_node(self, audio, model_settings):
            return Agent.default.stt_node(self, tap(audio, on_events=handle), model_settings)

Frames are `rtc.AudioFrame`s (interleaved int16 at any rate and channel count) or `rtc.AudioFrameEvent`s holding
one. LiveKit frames carry no timestamps, so rows are stamped on the sample clock: `pts_us` is the audio received
since the first frame. Inference runs inline (well under a millisecond per 10 ms frame on one core); pass a
preloaded `session` (`isocue.voice_rcs.load_session()`) to share one ONNX session across streams.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncIterable, AsyncIterator, Callable
from typing import Any

from isocue.stream import StreamEvent, TrackId
from isocue.voice_rcs import WEIGHTS, VoiceRCS, load_session
from isocue.weights import WeightSpec

_log = logging.getLogger(__name__)


async def _model(session: Any, weights: str | WeightSpec, track_id: TrackId) -> VoiceRCS:
    if session is None:  # a first run may download the weights: keep the event loop free meanwhile
        session = await asyncio.to_thread(load_session, weights)
    return VoiceRCS(session, track_id=track_id)


def _read(model: VoiceRCS, item: Any) -> list[StreamEvent]:
    frame = getattr(item, "frame", item)  # an rtc.AudioFrameEvent from rtc.AudioStream, or an rtc.AudioFrame
    rows = model.push(frame.data, sample_rate=frame.sample_rate, num_channels=frame.num_channels)
    return [StreamEvent(model.producer_id, "steps", row) for row in rows]


async def events(
    source: Any, *, session: Any = None, weights: str | WeightSpec = WEIGHTS, track_id: TrackId | None = None
) -> AsyncIterator[StreamEvent]:
    """`StreamEvent`s of one audio source: an `rtc.Track` (read through `rtc.AudioStream` at its default 48 kHz mono
    and closed when the iteration ends; `track_id` defaults to the track's sid) or any async iterable of frames."""
    stream = None
    if not hasattr(source, "__aiter__"):
        try:
            from livekit import rtc
        except ImportError as exc:
            raise ImportError('reading a LiveKit track needs the LiveKit SDK: pip install "isocue[livekit]"') from exc
        if track_id is None:
            track_id = getattr(source, "sid", None)
        stream = source = rtc.AudioStream.from_track(track=source)
    try:
        model = await _model(session, weights, 0 if track_id is None else track_id)
        async for item in source:
            for event in _read(model, item):
                yield event
    finally:
        if stream is not None:
            await stream.aclose()


async def tap(
    frames: AsyncIterable[Any],
    on_events: Callable[[list[StreamEvent]], Any],
    *,
    session: Any = None,
    weights: str | WeightSpec = WEIGHTS,
    track_id: TrackId = 0,
) -> AsyncIterator[Any]:
    """Yield `frames` unchanged, reading each one first; `on_events` (sync or async) receives each frame's events.

    Reading never interrupts the frames: a frame the model cannot read is logged and its stream restarts from
    fresh state on the same clock, and an exception raised by `on_events` is logged.
    """
    model = await _model(session, weights, track_id)
    async for item in frames:
        try:
            batch = _read(model, item)
        except Exception:
            _log.warning("isocue-voice-rcs could not read a frame; its stream restarts from fresh state", exc_info=True)
            model.reset(model.clock_us)
            batch = []
        if batch:
            try:
                if inspect.isawaitable(result := on_events(batch)):
                    await result
            except Exception:
                _log.exception("on_events raised on isocue-voice-rcs events")
        yield item
