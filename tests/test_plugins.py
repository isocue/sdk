"""LiveKit and Pipecat plugins on mock frames, offline: neither framework is installed in the test env, so the stubs
below mirror exactly the API surface the plugins use (livekit 1.4 `rtc.AudioFrame`/`AudioStream`, pipecat-ai 1.19
`Frame` dataclasses and `FrameProcessor`), as read from those releases' sources."""

from __future__ import annotations

import asyncio
import enum
import importlib
import itertools
import logging
import sys
import types
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from conftest import SR, speechlike

import isocue.plugins
from isocue.plugins import livekit as lk
from isocue.resample import Resampler
from isocue.stream import StreamEvent
from isocue.voice_rcs import PRODUCER_ID, VoiceRCS


def stereo_48k(seconds: float = 1.5, seed: int = 11) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, 0.1, (round(48000 * seconds), 2))
    return np.round(noise * 32767).clip(-32768, 32767).astype("<i2")


def expected_rows(session, stereo: np.ndarray, track_id: Any = 0) -> list[dict]:
    mono = (stereo.astype(np.float32) / 32768.0).mean(axis=1, dtype=np.float32)
    return VoiceRCS(session, track_id=track_id).push(Resampler(48000, SR)(mono))


# --- LiveKit -------------------------------------------------------------------------------------------------------


class AudioFrame:
    """livekit.rtc.AudioFrame (1.4): interleaved int16; `data` is a memoryview of format 'h'."""

    def __init__(self, data: bytes, sample_rate: int, num_channels: int, samples_per_channel: int) -> None:
        self._data = bytearray(data)
        self.sample_rate, self.num_channels, self.samples_per_channel = sample_rate, num_channels, samples_per_channel

    @property
    def data(self) -> memoryview:
        return memoryview(self._data).cast("B")[: self.num_channels * self.samples_per_channel * 2].cast("h")


@dataclass
class AudioFrameEvent:
    frame: AudioFrame


def lk_frames(stereo: np.ndarray, per_frame: int = 480) -> list[AudioFrame]:
    return [
        AudioFrame(c.tobytes(), 48000, 2, len(c)) for c in np.split(stereo, range(per_frame, len(stereo), per_frame))
    ]


async def agen(items):
    for item in items:
        await asyncio.sleep(0)
        yield item


def collect(aiter) -> list:
    async def go():
        return [x async for x in aiter]

    return asyncio.run(go())


def test_livekit_events_from_frames_match_the_runner(rcs_session) -> None:
    stereo = stereo_48k()
    events = collect(lk.events(agen(lk_frames(stereo)), session=rcs_session, track_id="alice"))
    assert all(isinstance(e, StreamEvent) and (e.producer_id, e.table) == (PRODUCER_ID, "steps") for e in events)
    assert [e.row for e in events] == expected_rows(rcs_session, stereo, "alice") and len(events) == 150
    wrapped = collect(lk.events(agen([AudioFrameEvent(f) for f in lk_frames(stereo, 960)]), session=rcs_session))
    assert [e.row for e in wrapped] == expected_rows(rcs_session, stereo)  # AudioFrameEvents, 20 ms frames


def test_livekit_events_from_a_track_open_and_close_an_audio_stream(rcs_session, monkeypatch) -> None:
    opened: list[Any] = []

    class AudioStream:
        def __init__(self, items) -> None:
            self._items, self.closed = iter(items), False

        @classmethod
        def from_track(
            cls,
            *,
            track,
            loop=None,
            capacity=0,
            sample_rate=48000,
            num_channels=1,
            frame_size_ms=None,
            noise_cancellation=None,
            auto_close_noise_cancellation=False,
        ):
            assert (sample_rate, num_channels) == (48000, 1)  # LiveKit's defaults: the sdk resamples itself
            stream = cls([AudioFrameEvent(f) for f in track.frames])
            opened.append(stream)
            return stream

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._items)
            except StopIteration:
                raise StopAsyncIteration from None

        async def aclose(self) -> None:
            self.closed = True

    rtc = types.SimpleNamespace(AudioStream=AudioStream)
    monkeypatch.setitem(sys.modules, "livekit", types.SimpleNamespace(rtc=rtc, __path__=[]))
    monkeypatch.setitem(sys.modules, "livekit.rtc", rtc)
    mono = np.round(speechlike(48000) * 32767).astype("<i2")
    track = types.SimpleNamespace(
        sid="TR_abc", frames=[AudioFrame(c.tobytes(), 48000, 1, len(c)) for c in mono.reshape(-1, 480)]
    )
    events = collect(lk.events(track, session=rcs_session))
    assert {e.row["track_id"] for e in events} == {"TR_abc"} and len(events) == 175 and opened[0].closed

    async def first_then_stop():
        gen = lk.events(track, session=rcs_session, track_id=7)
        event = await anext(gen)
        await gen.aclose()  # the consumer stops early: the AudioStream is still closed
        return event

    assert asyncio.run(first_then_stop()).row["track_id"] == 7 and opened[1].closed


def test_livekit_track_without_the_sdk_names_the_extra(rcs_session, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "livekit", None)
    with pytest.raises(ImportError, match=r"isocue\[livekit\]"):
        collect(lk.events(types.SimpleNamespace(sid="TR"), session=rcs_session))


def test_livekit_tap_passes_frames_through_and_reports_events(rcs_session, caplog) -> None:
    stereo = stereo_48k()
    frames = lk_frames(stereo)
    seen: list[StreamEvent] = []
    out = collect(lk.tap(agen(frames), seen.extend, session=rcs_session))
    assert out == frames and all(a is b for a, b in zip(out, frames, strict=True))  # the very same objects
    assert [e.row for e in seen] == expected_rows(rcs_session, stereo)

    async def slow_consumer(batch):
        await asyncio.sleep(0)
        seen_async.extend(batch)

    seen_async: list[StreamEvent] = []
    assert collect(lk.tap(agen(frames), slow_consumer, session=rcs_session)) == frames
    assert [e.row for e in seen_async] == [e.row for e in seen]

    def broken(batch):
        raise RuntimeError("callback bug")

    broken_frame = AudioFrame(bytes(1920), 48_001, 2, 480)  # a rate no filter is built for: the stream restarts
    with caplog.at_level(logging.WARNING, logger=lk.__name__):
        out = collect(lk.tap(agen([*frames[:10], broken_frame, *frames[10:]]), broken, session=rcs_session))
    assert len(out) == len(frames) + 1  # neither a bad frame nor a failing callback stops the audio
    assert any("could not read a frame" in r.message for r in caplog.records)
    assert any("on_events raised" in r.message for r in caplog.records)


# --- Pipecat -------------------------------------------------------------------------------------------------------

_ids = itertools.count()


@dataclass
class Frame:
    """pipecat.frames.frames.Frame (1.19): every base field is init=False, set in __post_init__."""

    id: int = field(init=False)
    name: str = field(init=False)
    pts: int | None = field(init=False)
    metadata: dict[str, Any] = field(init=False)
    transport_source: str | None = field(init=False)
    interruptible: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        self.id = next(_ids)
        self.name = f"{type(self).__name__}#{self.id}"
        self.pts, self.metadata, self.transport_source = None, {}, None


@dataclass
class SystemFrame(Frame):
    pass


@dataclass
class ControlFrame(Frame):
    pass


@dataclass
class DataFrame(Frame):
    pass


@dataclass
class StartFrame(SystemFrame):
    audio_in_sample_rate: int = 16000


@dataclass
class EndFrame(ControlFrame):
    reason: Any | None = None


@dataclass
class CancelFrame(SystemFrame):
    reason: Any | None = None


@dataclass
class TextFrame(DataFrame):
    text: str


@dataclass
class InputAudioRawFrame(SystemFrame):
    audio: bytes
    sample_rate: int
    num_channels: int


@dataclass
class UserAudioRawFrame(InputAudioRawFrame):
    user_id: str = ""


class FrameDirection(enum.Enum):
    DOWNSTREAM = 1
    UPSTREAM = 2


class FrameProcessor:
    """pipecat.processors.frame_processor.FrameProcessor (1.19): keyword-only init; forwards nothing by itself."""

    def __init__(self, *, name: str | None = None, enable_direct_mode: bool = False, metrics: Any = None) -> None:
        self.name = name or type(self).__name__
        self.base_seen: list[Frame] = []
        self.pushed: list[tuple[Frame, FrameDirection]] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        self.base_seen.append(frame)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        self.pushed.append((frame, direction))


@pytest.fixture
def pipecat(monkeypatch):
    frames_mod = types.ModuleType("pipecat.frames.frames")
    for cls in (
        Frame,
        SystemFrame,
        ControlFrame,
        DataFrame,
        StartFrame,
        EndFrame,
        CancelFrame,
        TextFrame,
        InputAudioRawFrame,
        UserAudioRawFrame,
    ):
        setattr(frames_mod, cls.__name__, cls)
    processor_mod = types.ModuleType("pipecat.processors.frame_processor")
    processor_mod.FrameDirection, processor_mod.FrameProcessor = FrameDirection, FrameProcessor
    for name in ("pipecat", "pipecat.frames", "pipecat.processors"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "pipecat.frames.frames", frames_mod)
    monkeypatch.setitem(sys.modules, "pipecat.processors.frame_processor", processor_mod)
    sys.modules.pop("isocue.plugins.pipecat", None)
    yield importlib.import_module("isocue.plugins.pipecat")
    sys.modules.pop("isocue.plugins.pipecat", None)
    isocue.plugins.__dict__.pop("pipecat", None)


def feed(processor, frames: list[Frame], direction=FrameDirection.DOWNSTREAM) -> None:
    async def go():
        for f in frames:
            await processor.process_frame(f, direction)

    asyncio.run(go())


def audio_frames(stereo: np.ndarray, per_frame: int = 960, cls=InputAudioRawFrame, **kw) -> list[InputAudioRawFrame]:
    chunks = np.split(stereo, range(per_frame, len(stereo), per_frame))
    return [cls(audio=c.tobytes(), sample_rate=48000, num_channels=2, **kw) for c in chunks]


def test_pipecat_forwards_every_frame_first_then_its_events(pipecat, rcs_session) -> None:
    stereo = stereo_48k()
    received: list[list[StreamEvent]] = []
    proc = pipecat.VoiceRCSProcessor(session=rcs_session, on_events=received.append, name="rcs")
    inputs = [StartFrame(), TextFrame(text="hi"), *audio_frames(stereo), EndFrame()]
    feed(proc, inputs)
    assert proc.base_seen == inputs  # super().process_frame runs for every frame
    forwarded = [f for f, _ in proc.pushed if not isinstance(f, pipecat.BehaviorStreamFrame)]
    assert forwarded == inputs and all(d is FrameDirection.DOWNSTREAM for _, d in proc.pushed)
    pushed = [f for f, _ in proc.pushed]
    for i, f in enumerate(pushed):
        if isinstance(f, pipecat.BehaviorStreamFrame):
            assert isinstance(f, SystemFrame) and isinstance(
                pushed[i - 1], InputAudioRawFrame
            )  # right behind its audio
    batches = [f.events for f in pushed if isinstance(f, pipecat.BehaviorStreamFrame)]
    assert batches == received and len(batches) == 75  # one batch per 20 ms frame
    assert [e.row for batch in batches for e in batch] == expected_rows(rcs_session, stereo)


def test_pipecat_reads_each_user_on_their_own_stream(pipecat, rcs_session) -> None:
    alice, bob = stereo_48k(seed=1), stereo_48k(seed=2)
    proc = pipecat.VoiceRCSProcessor(session=rcs_session, push_events=False, on_events=(got := []).append)
    a, b = (
        audio_frames(alice, cls=UserAudioRawFrame, user_id="alice"),
        audio_frames(bob, cls=UserAudioRawFrame, user_id="bob"),
    )
    feed(proc, [StartFrame(), *itertools.chain.from_iterable(zip(a, b, strict=True))])
    rows = [e.row for batch in got for e in batch]
    assert [r for r in rows if r["track_id"] == "alice"] == expected_rows(rcs_session, alice, "alice")
    assert [r for r in rows if r["track_id"] == "bob"] == expected_rows(rcs_session, bob, "bob")
    assert not any(isinstance(f, pipecat.BehaviorStreamFrame) for f, _ in proc.pushed)


def test_pipecat_start_frame_restarts_streams_and_async_callbacks_run(pipecat, rcs_session) -> None:
    stereo = stereo_48k(0.5)
    seen: list[StreamEvent] = []

    async def on_events(batch):
        await asyncio.sleep(0)
        seen.extend(batch)

    proc = pipecat.VoiceRCSProcessor(session=rcs_session, on_events=on_events)
    feed(proc, [StartFrame(), *audio_frames(stereo), StartFrame(), *audio_frames(stereo)])
    half = len(seen) // 2
    assert [e.row for e in seen[:half]] == [e.row for e in seen[half:]] == expected_rows(rcs_session, stereo)
    proc.pushed.clear()
    feed(proc, audio_frames(stereo), FrameDirection.UPSTREAM)  # only the user's downstream audio is read
    assert all(not isinstance(f, pipecat.BehaviorStreamFrame) for f, _ in proc.pushed) and len(proc.pushed) == 25


def test_pipecat_bad_frame_raises_after_forwarding_and_the_stream_recovers(pipecat, rcs_session) -> None:
    stereo = stereo_48k(0.5)
    proc = pipecat.VoiceRCSProcessor(session=rcs_session, push_events=False, on_events=(got := []).append)
    good = audio_frames(stereo)
    feed(proc, [StartFrame(), *good[:10]])
    bad = InputAudioRawFrame(audio=b"\x00\x00" * 3, sample_rate=48000, num_channels=2)
    with pytest.raises(ValueError, match="whole frames"):
        feed(proc, [bad])
    assert proc.pushed[-1][0] is bad  # forwarded before it was read: the pipeline never loses audio
    feed(proc, good[10:])
    rows = [e.row for batch in got for e in batch]
    assert [r["pts_us"] for r in rows] == sorted({r["pts_us"] for r in rows})  # one clock, strictly increasing


def test_pipecat_without_a_session_or_framework_fails_closed(pipecat, monkeypatch) -> None:
    with pytest.raises(Exception, match="pins no isocue-voice-rcs weights"):
        pipecat.VoiceRCSProcessor()
    monkeypatch.setitem(sys.modules, "pipecat.frames.frames", None)
    sys.modules.pop("isocue.plugins.pipecat", None)
    with pytest.raises(ImportError, match=r"isocue\[pipecat\]"):
        importlib.import_module("isocue.plugins.pipecat")
