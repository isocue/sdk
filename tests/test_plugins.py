"""LiveKit and Pipecat plugins on mock frames, offline: neither framework is installed in the test env, so the stubs
below mirror exactly the API surface the plugins use (livekit 1.4 `rtc.AudioFrame`/`AudioStream`, pipecat-ai 1.19
`Frame` dataclasses, `FrameProcessor` and the Alpha `pipecat.expressive.perception`), as read from those releases'
sources."""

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
from conftest import SR, session_of, speechlike, step_graph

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


@dataclass
class TranscriptionFrame(TextFrame):
    """Final transcription; Interim and Eager transcriptions are siblings under TextFrame, not subclasses."""

    user_id: str
    timestamp: str
    language: Any | None = None
    result: Any | None = None
    finalized: bool = False
    speaker: Any | None = None
    perception: list[Any] | None = field(default=None, kw_only=True)


@dataclass
class InterimTranscriptionFrame(TextFrame):
    user_id: str
    timestamp: str
    language: Any | None = None
    result: Any | None = None
    speaker: Any | None = None
    perception: list[Any] | None = field(default=None, kw_only=True)


@dataclass
class ServiceMetadataFrame(SystemFrame):
    service_name: str
    user_turn_strategies: Any | None = field(default=None, kw_only=True)


@dataclass
class PerceptionMetadataFrame(ServiceMetadataFrame):
    perception: Any  # PerceptionCapabilities


@dataclass
class PerceptionSignal:
    """pipecat.expressive.perception (1.19, Alpha): a signal is read as labels or as a value."""

    name: str
    labels: list[tuple[str, float]] = field(default_factory=list)
    value: float | None = None


@dataclass
class PerceptionTerm:
    name: str
    description: str = ""
    labels: list[str] = field(default_factory=list)


@dataclass
class PerceptionCapabilities:
    signals: list[PerceptionTerm] = field(default_factory=list)

    def merge(self, other: PerceptionCapabilities) -> PerceptionCapabilities:
        """Earlier producer's terms first; a shared name keeps the first non-empty description (1.19 behavior)."""
        terms = {t.name: t for t in self.signals}
        for t in other.signals:
            old = terms.get(t.name)
            terms[t.name] = t if old is None else PerceptionTerm(t.name, old.description or t.description, old.labels)
        return PerceptionCapabilities(list(terms.values()))


def merge_perception(merged: list[PerceptionSignal] | None, reading: list[PerceptionSignal]) -> list[PerceptionSignal]:
    """Per signal name the higher value (1.19 behavior for value signals; label signals pass through here)."""
    signals = {s.name: s for s in merged or []}
    for s in reading:
        old = signals.get(s.name)
        signals[s.name] = s if old is None else PerceptionSignal(s.name, value=max(old.value, s.value))
    return list(signals.values())


class FrameDirection(enum.Enum):
    DOWNSTREAM = 1
    UPSTREAM = 2


class FrameProcessor:
    """pipecat.processors.frame_processor.FrameProcessor (1.19): keyword-only init; forwards nothing by itself."""

    def __init__(self, *, name: str | None = None, enable_direct_mode: bool = False, metrics: Any = None) -> None:
        self.name = name or type(self).__name__
        self.base_seen: list[Frame] = []
        self.pushed: list[tuple[Frame, FrameDirection]] = []
        self.perception_at_push: list[Any] = []  # what a frame carried at the moment it was forwarded

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        self.base_seen.append(frame)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        self.pushed.append((frame, direction))
        self.perception_at_push.append(getattr(frame, "perception", None))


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
        TranscriptionFrame,
        InterimTranscriptionFrame,
        ServiceMetadataFrame,
        PerceptionMetadataFrame,
    ):
        setattr(frames_mod, cls.__name__, cls)
    processor_mod = types.ModuleType("pipecat.processors.frame_processor")
    processor_mod.FrameDirection, processor_mod.FrameProcessor = FrameDirection, FrameProcessor
    perception_mod = types.ModuleType("pipecat.expressive.perception")
    for obj in (PerceptionSignal, PerceptionTerm, PerceptionCapabilities, merge_perception):
        setattr(perception_mod, obj.__name__, obj)
    for name in ("pipecat", "pipecat.frames", "pipecat.processors", "pipecat.expressive"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "pipecat.frames.frames", frames_mod)
    monkeypatch.setitem(sys.modules, "pipecat.processors.frame_processor", processor_mod)
    monkeypatch.setitem(sys.modules, "pipecat.expressive.perception", perception_mod)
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


# --- Pipecat expressive perception (opt-in; Pipecat's Alpha API) -----------------------------------------------------


def final(user: str = "", **kw: Any) -> TranscriptionFrame:
    return TranscriptionFrame(text="hi", user_id=user, timestamp="2026-12-21T12:00:00Z", **kw)


def peak(rows: list[dict], user: Any, column: str) -> float:
    return round(max(r[column] for r in rows if r["track_id"] == user), 2)


def reading(rows: list[dict], user: Any) -> list[PerceptionSignal]:
    return [
        PerceptionSignal("laughter", value=peak(rows, user, "laugh_prob")),
        PerceptionSignal("filler", value=peak(rows, user, "filler_prob")),
    ]


def test_pipecat_perception_off_changes_nothing_and_needs_no_expressive_api(pipecat, rcs_session, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pipecat.expressive", None)
    monkeypatch.setitem(sys.modules, "pipecat.expressive.perception", None)
    proc = pipecat.VoiceRCSProcessor(session=rcs_session)
    earlier = PerceptionMetadataFrame(
        service_name="reader", perception=PerceptionCapabilities([PerceptionTerm("tone")])
    )
    interim, transcript = InterimTranscriptionFrame(text="h", user_id="", timestamp="t"), final()
    inputs = [StartFrame(), earlier, *audio_frames(stereo_48k(0.5)), interim, transcript, EndFrame()]
    feed(proc, inputs)
    assert [f for f, _ in proc.pushed if not isinstance(f, pipecat.BehaviorStreamFrame)] == inputs
    assert transcript.perception is None and interim.perception is None
    with pytest.raises(ImportError, match="expressive conversation"):
        pipecat.VoiceRCSProcessor(session=rcs_session, emit_perception=True)


def test_pipecat_perception_reads_each_users_window_into_final_transcriptions(pipecat, rcs_session) -> None:
    rows: list[dict] = []
    proc = pipecat.VoiceRCSProcessor(
        session=rcs_session, emit_perception=True, push_events=False, on_events=lambda b: rows.extend(e.row for e in b)
    )
    feed(proc, [StartFrame()])
    declared = proc.pushed[1][0]  # right behind the StartFrame
    assert isinstance(declared, PerceptionMetadataFrame) and declared.service_name == proc.name
    assert [(t.name, bool(t.description)) for t in declared.perception.signals] == [
        ("laughter", True),
        ("filler", True),
    ]
    alice = audio_frames(stereo_48k(0.6, seed=1), cls=UserAudioRawFrame, user_id="alice")
    bob = audio_frames(stereo_48k(0.6, seed=2), cls=UserAudioRawFrame, user_id="bob")
    feed(proc, list(itertools.chain.from_iterable(zip(alice, bob, strict=True))))
    interim, first = InterimTranscriptionFrame(text="ha", user_id="alice", timestamp="t"), final("alice")
    feed(proc, [interim, first])
    assert interim.perception is None and first.perception == reading(rows, "alice")  # interim keeps the window
    assert proc.perception_at_push[[f for f, _ in proc.pushed].index(first)] == first.perception  # read, then sent on
    again = final("alice")
    feed(proc, [again])
    assert again.perception is None  # nothing heard since: no reading at all, never zeros
    carried = [PerceptionSignal("laughter", value=0.99), PerceptionSignal("tone", labels=[("neutral", 0.8)])]
    from_bob = final("bob", perception=list(carried))
    feed(proc, [from_bob])
    bob_reading = reading(rows, "bob")
    assert from_bob.perception == [
        PerceptionSignal("laughter", value=max(0.99, bob_reading[0].value)),
        carried[1],
        bob_reading[1],
    ]
    start = len(rows)
    feed(proc, audio_frames(np.zeros((14400, 2), "<i2"), cls=UserAudioRawFrame, user_id="alice"))  # 0.3 s silence
    later = final("alice")
    feed(proc, [later])
    assert reading(rows[start:], "alice") != reading(rows, "alice")  # the windows tell apart: the test can fail
    assert later.perception == reading(rows[start:], "alice")
    assert {s.name for t in (first, from_bob, later) for s in t.perception} == {"laughter", "filler", "tone"}


def test_pipecat_perception_declares_after_earlier_producers_and_restarts_windows(pipecat, rcs_session) -> None:
    proc = pipecat.VoiceRCSProcessor(session=rcs_session, emit_perception=True, push_events=False)
    signals = [PerceptionTerm("tone", "how the user sounds"), PerceptionTerm("laughter")]
    earlier = PerceptionMetadataFrame(service_name="voice_reader", perception=PerceptionCapabilities(signals))
    feed(proc, [StartFrame(), earlier])
    declared = [f for f, _ in proc.pushed if isinstance(f, PerceptionMetadataFrame)]
    assert earlier not in declared and len(declared) == 2  # swallowed, then declared again merged with ours
    merged = declared[-1].perception.signals
    assert [t.name for t in merged] == ["tone", "laughter", "filler"] and merged[1].description.startswith("Highest")
    feed(proc, [*audio_frames(stereo_48k(0.3), cls=UserAudioRawFrame, user_id="alice"), StartFrame()])
    restarted = final("alice")
    feed(proc, [restarted])
    assert restarted.perception is None  # a StartFrame starts every window afresh
    upstream = PerceptionMetadataFrame(service_name="x", perception=PerceptionCapabilities())
    feed(proc, [upstream], FrameDirection.UPSTREAM)
    assert proc.pushed[-1] == (upstream, FrameDirection.UPSTREAM)  # only downstream declarations are merged
    feed(proc, audio_frames(stereo_48k(0.3)))  # plain InputAudioRawFrames: STT names their user ""
    plain = final("")
    feed(proc, [plain])
    assert [s.name for s in plain.perception] == ["laughter", "filler"]


def test_pipecat_perception_follows_the_heads_the_weights_carry(pipecat) -> None:
    proc = pipecat.VoiceRCSProcessor(session=session_of(step_graph(heads=("filler", "stress"))), emit_perception=True)
    transcript = final()
    feed(proc, [StartFrame(), *audio_frames(stereo_48k(0.3)), transcript])
    declared = [f for f, _ in proc.pushed if isinstance(f, PerceptionMetadataFrame)]
    assert [t.name for t in declared[0].perception.signals] == [s.name for s in transcript.perception] == ["filler"]
    proc = pipecat.VoiceRCSProcessor(session=session_of(step_graph(heads=("stress",))), emit_perception=True)
    transcript = final()
    feed(proc, [StartFrame(), *audio_frames(stereo_48k(0.3)), transcript])
    assert transcript.perception is None and not any(isinstance(f, PerceptionMetadataFrame) for f, _ in proc.pushed)
