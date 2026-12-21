"""isocue-voice-rcs runner on a real ONNX Runtime session over a tiny in-memory step graph (tests/conftest.py):
contract parsing, causality, reset and chunk invariance, live-frame conversion, zero disk I/O, latency, weights."""

from __future__ import annotations

import builtins
import gc
import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import HEADS, HOP, SR, session_of, speechlike, step_graph

from isocue import weights
from isocue.audio import STEP_US
from isocue.resample import Resampler
from isocue.stream import StreamEvent
from isocue.voice_rcs import LATENCY_BUDGET_MS_P99, PRODUCER_ID, WEIGHTS, VoiceRCS, load_session
from isocue.weights import WeightsIntegrityError, WeightSpec, WeightsUnavailableError

PROB_COLUMNS = [f"{h}_prob" for h in HEADS]


def run(rcs: VoiceRCS, pcm, chunk: int | None = None, **live) -> list[dict]:
    step = len(pcm) if chunk is None else chunk
    return [row for i in range(0, len(pcm), step) for row in rcs.push(pcm[i : i + step], **live)]


def test_rows_equal_a_hand_driven_session(rcs_session) -> None:
    pcm = speechlike()
    rows = VoiceRCS(rcs_session, track_id="spk").push(pcm)
    feeds = {i.name: np.zeros(i.shape, np.float32) for i in rcs_session.get_inputs()[1:]}
    expected = []
    for k in range(pcm.size // HOP):
        probs, *state = rcs_session.run(None, {"pcm": pcm[k * HOP : (k + 1) * HOP].reshape(1, HOP), **feeds})
        feeds = {"pcm_tail": state[0], "conv_cache": state[1], "gru_h": state[2]}  # by name, independently
        expected.append(
            {"pts_us": (k + 1) * STEP_US, "step_idx": k + 1, "track_id": "spk"}
            | {c: round(float(p), 4) for c, p in zip(PROB_COLUMNS, probs[0], strict=True)}
        )
    assert rows == expected and len(rows) == 175
    assert len({r["filler_prob"] for r in rows}) > 50  # the state carries the audio: outputs move with it


def test_any_chunking_and_int16_bytes_are_bit_identical(rcs_session) -> None:
    pcm = speechlike()
    reference = run(VoiceRCS(rcs_session), pcm)
    assert run(VoiceRCS(rcs_session), pcm, 1) == reference
    assert run(VoiceRCS(rcs_session), pcm, 333) == reference
    rng, rcs, rows, i = np.random.default_rng(7), VoiceRCS(rcs_session), [], 0
    while i < pcm.size:
        n = int(rng.integers(0, 2500))
        rows, i = rows + rcs.push(pcm[i : i + n]), i + n
    assert rows == reference
    pcm16 = np.round(pcm * 32767).astype("<i2")
    reference16 = run(VoiceRCS(rcs_session), pcm16)
    assert run(VoiceRCS(rcs_session), pcm16.tobytes(), 1001) == reference16  # odd packets split samples in half
    assert run(VoiceRCS(rcs_session), pcm16.astype(">i2")) == reference16


def test_streams_sharing_a_session_stay_independent(rcs_session) -> None:
    a, b = speechlike(), speechlike()[::-1].copy()
    alone_a, alone_b = run(VoiceRCS(rcs_session, track_id="a"), a), run(VoiceRCS(rcs_session, track_id="b"), b)
    ra, rb, mixed_a, mixed_b = VoiceRCS(rcs_session, track_id="a"), VoiceRCS(rcs_session, track_id="b"), [], []
    for i in range(0, a.size, 320):  # interleaved 20 ms frames, as two users of one pipeline
        mixed_a += ra.push(a[i : i + 320])
        mixed_b += rb.push(b[i : i + 320])
    assert (mixed_a, mixed_b) == (alone_a, alone_b)


def test_causal_prefix_invariance_under_future_mutation(rcs_session) -> None:
    pcm = speechlike()
    rows = VoiceRCS(rcs_session).push(pcm)
    rng = np.random.default_rng(3)
    for cutoff_us in (437_000, 1_000_000, 1_234_567):
        mutated = pcm.copy()
        cut = -(-cutoff_us * SR // 1_000_000)  # first sample at or after the cutoff
        mutated[cut:] = (0.3 * rng.standard_normal(mutated.size - cut)).astype(np.float32)
        m_rows = VoiceRCS(rcs_session).push(mutated)
        assert [r for r in m_rows if r["pts_us"] <= cutoff_us] == [r for r in rows if r["pts_us"] <= cutoff_us]
        assert any(x != y for x, y in zip(m_rows, rows, strict=True))  # the future mutation was visible


def test_reset_starts_a_fresh_stream_on_the_grid(rcs_session) -> None:
    pcm = speechlike()
    rcs = VoiceRCS(rcs_session)
    first = rcs.push(pcm)
    assert rcs.clock_us == first[-1]["pts_us"] == 1_750_000
    rcs.push(np.ones(1000, np.float32))  # leaves state, a partial hop and a clock behind
    rcs.reset(start_us=7_000_000)
    assert rcs.clock_us == 7_000_000
    again = rcs.push(pcm)
    assert [{**r, "pts_us": r["pts_us"] - 7_000_000, "step_idx": r["step_idx"] - 700} for r in again] == first
    assert all(r["pts_us"] == r["step_idx"] * STEP_US for r in again)
    with pytest.raises(ValueError, match="multiple of STEP_US"):
        rcs.reset(12_345)
    with pytest.raises(ValueError, match="multiple of STEP_US"):
        VoiceRCS(rcs_session, start_us=-STEP_US)


def test_rows_are_json_ready_tables_rows(rcs_session) -> None:
    rcs = VoiceRCS(rcs_session, track_id=np.int64(3), start_us=np.int64(20_000))
    rows = rcs.push(speechlike())
    assert rcs.producer_id == PRODUCER_ID and rcs.heads == HEADS and rcs.weights_sha256 == "sha256:" + "ab" * 32
    assert [c.name for c in rcs.columns] == ["pts_us", "step_idx", *PROB_COLUMNS]
    assert {(c.kind, c.unit, c.bounds) for c in rcs.columns[2:]} == {("number", "prob", (0.0, 1.0))}
    assert rows[0]["pts_us"] == 30_000 and all(
        list(r) == ["pts_us", "step_idx", "track_id", *PROB_COLUMNS] for r in rows
    )
    assert all(type(r["track_id"]) is int and type(r["pts_us"]) is int for r in rows)
    assert all(
        type(r[c]) is float and 0.0 <= r[c] <= 1.0 and r[c] == round(r[c], 4) for r in rows for c in PROB_COLUMNS
    )
    event = StreamEvent(rcs.producer_id, "steps", rows[0])
    assert json.loads(json.dumps(event.to_dict(), allow_nan=False))["row"] == rows[0]


def test_the_file_metadata_decides_the_heads() -> None:
    rcs = VoiceRCS(session_of(step_graph(heads=("filler",))))
    rows = rcs.push(speechlike())
    assert rcs.heads == ("filler",) and list(rows[0]) == ["pts_us", "step_idx", "track_id", "filler_prob"]


@pytest.mark.parametrize(
    ("graph", "message"),
    [
        (dict(meta={"isocue.outputs": None}), "no 'isocue.outputs'"),
        (dict(meta={"isocue.producer_id": None}), "no 'isocue.producer_id'"),
        (dict(meta={"isocue.lookahead_us": "40000"}), "lookahead 0"),
        (dict(meta={"isocue.step_us": "20000"}), "every 10000 us"),
        (dict(meta={"isocue.sample_rate": "8000"}), "every 10000 us"),
        (dict(meta={"isocue.hop_samples": "-160"}), "non-negative integer"),
        (dict(meta={"isocue.state": "gru_h,pcm_tail,conv_cache"}), "I/O must be"),
        (dict(meta={"isocue.outputs": "stress,laugh,stress"}), "unique lowercase"),
        (dict(meta={"isocue.outputs": "Stress,laugh,filler"}), "unique lowercase"),
        (dict(meta={"isocue.outputs": "stress,laugh"}), "names 2 heads"),
        (dict(out_names=("probs", "tail_out", "conv_cache_out", "gru_h_out")), "I/O must be"),
        (dict(pcm_dim="n"), "static shape"),
    ],
)
def test_graphs_off_the_export_contract_are_refused(graph: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        VoiceRCS(session_of(step_graph(**graph)))


class Wrapped:
    """A real session whose `run` can fail once or return chosen probabilities."""

    def __init__(self, inner, *, fail_at: int = 0, probs: float | None = None) -> None:
        self.inner, self.fail_at, self.probs, self.calls = inner, fail_at, probs, 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def run(self, names, feeds):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("transient runtime failure")
        out = self.inner.run(names, feeds)
        if self.probs is not None:
            out[0] = np.full_like(out[0], self.probs)
        return out


def test_errors_close_the_stream_until_reset(rcs_session) -> None:
    pcm = speechlike()
    rcs = VoiceRCS(Wrapped(rcs_session, fail_at=40))
    with pytest.raises(RuntimeError, match="transient"):
        rcs.push(pcm)
    with pytest.raises(RuntimeError, match="reset"):  # partial state is never reused silently
        rcs.push(pcm)
    rcs.reset()
    assert rcs.push(pcm) == VoiceRCS(rcs_session).push(pcm)
    for bad in (float("nan"), 1.5, -0.25):
        with pytest.raises(ValueError, match=r"probabilities in \[0, 1\]"):
            VoiceRCS(Wrapped(rcs_session, probs=bad)).push(pcm[:HOP])
    rcs = VoiceRCS(rcs_session)
    with pytest.raises(ValueError, match="mono"):  # refused input changes nothing: the stream stays open
        rcs.push(np.zeros((HOP, 2), np.float32))
    with pytest.raises(TypeError, match="int16 or floating"):
        rcs.push(np.zeros(HOP, np.int32))
    with pytest.raises(ValueError, match="whole frames"):
        rcs.push(np.zeros(321, np.int16), sample_rate=SR, num_channels=2)
    assert rcs.push(pcm) == VoiceRCS(rcs_session).push(pcm)


def test_live_frames_are_mixed_to_mono_and_resampled(rcs_session) -> None:
    rng = np.random.default_rng(11)
    stereo = np.round(rng.normal(0, 0.1, (48000 * 3 // 2, 2)) * 32767).clip(-32768, 32767).astype("<i2")
    mono = (stereo.astype(np.float32) / 32768.0).mean(axis=1, dtype=np.float32)
    expected = VoiceRCS(rcs_session).push(Resampler(48000, SR)(mono))
    frames = stereo.reshape(-1, 960)  # 10 ms LiveKit frames, interleaved
    rcs = VoiceRCS(rcs_session)
    got = [row for f in frames for row in rcs.push(f.tobytes(), sample_rate=48000, num_channels=2)]
    assert got == expected and len(got) == 150
    rcs = VoiceRCS(rcs_session)  # 20 ms frames as int16 arrays (Pipecat-style), same rows
    assert [row for f in stereo.reshape(-1, 1920) for row in rcs.push(f, sample_rate=48000, num_channels=2)] == expected
    native = speechlike()  # frames already at the model's rate skip the resampler entirely
    assert VoiceRCS(rcs_session).push(native, sample_rate=SR) == VoiceRCS(rcs_session).push(native)


def test_streaming_touches_no_files(rcs_session, monkeypatch: pytest.MonkeyPatch) -> None:
    pcm = speechlike()
    rcs = VoiceRCS(rcs_session)
    reference = VoiceRCS(rcs_session).push(pcm)

    def no_disk(*args, **kwargs):
        raise AssertionError(f"disk I/O while streaming: {args[:1]}")

    for target, name in ((builtins, "open"), (io, "open"), (os, "open"), (Path, "open")):
        monkeypatch.setattr(target, name, no_disk)
    assert run(rcs, pcm, 480) == reference
    live = np.repeat(pcm, 3)
    assert run(VoiceRCS(rcs_session), live, 480, sample_rate=48000)


def test_latency_p99_under_5ms_per_10ms_push(rcs_session) -> None:
    pcm = np.tile(speechlike(), 2)
    rcs = VoiceRCS(rcs_session)
    rcs.push(pcm[: 20 * HOP])  # warm-up
    timings = []
    gc.disable()
    try:
        for i in range(20 * HOP, pcm.size - HOP, HOP):
            t0 = time.perf_counter()
            rcs.push(pcm[i : i + HOP])
            timings.append(time.perf_counter() - t0)
    finally:
        gc.enable()
    assert np.percentile(timings, 99) * 1e3 < 5.0 < LATENCY_BUDGET_MS_P99["cpu_int8"]


def test_from_pretrained_verifies_weights_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def no_network(*args, **kwargs):
        raise AssertionError("network touched")

    monkeypatch.setattr(weights, "_urlopen", no_network)
    model = step_graph()
    spec = WeightSpec(
        filename="voice_rcs_test.onnx",
        sha256=hashlib.sha256(model).hexdigest(),
        size=len(model),
        license="Apache-2.0",
        hf_repo="isocue/isocue-voice-rcs",
        revision="test",
    )
    monkeypatch.setenv("ISOCUE_WEIGHTS_DIR", str(tmp_path))
    (tmp_path / spec.filename).write_bytes(model[:-1] + bytes([model[-1] ^ 1]))  # same size, one bit flipped
    with pytest.raises(WeightsIntegrityError):
        VoiceRCS.from_pretrained(spec)
    (tmp_path / spec.filename).write_bytes(model)
    rcs = VoiceRCS.from_pretrained(spec, track_id="u", start_us=10_000)
    assert rcs.push(speechlike()) == VoiceRCS(session_of(model), track_id="u", start_us=10_000).push(speechlike())
    with pytest.raises(WeightsUnavailableError, match="pins no isocue-voice-rcs weights"):
        load_session(WEIGHTS)  # nothing is pinned until the release lands its SHA-256 in isocue.weights
