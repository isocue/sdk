"""voice.acoustics.v1: raw-PCM golden values, bit-exact chunk invariance, causality, cadence, VAD runner, latency."""

from __future__ import annotations

import gc
import json
import time

import numpy as np
import pytest

from isocue.audio import COLUMNS, STEP_US, SileroVAD, VoiceAcoustics
from isocue.weights import WeightsUnavailableError, fetch

SR = 16000


class FakeSileroSession:
    """Stands in for the Silero v5 ONNX session (identical I/O contract); P(speech) is a logistic of chunk level."""

    def __init__(self, sample_rate: int = SR) -> None:
        self.chunk, self.context = (512, 64) if sample_rate == 16000 else (256, 32)
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def run(self, output_names, feeds):
        assert output_names == ["output", "stateN"]
        x, state, sr = feeds["input"], feeds["state"], feeds["sr"]
        assert x.dtype == np.float32 and x.shape == (1, self.context + self.chunk)
        assert state.dtype == np.float32 and state.shape == (2, 1, 128)
        assert sr.dtype == np.int64 and sr.shape == ()
        self.calls.append((x.copy(), state.copy()))
        level_db = 10.0 * np.log10(np.mean(np.square(x[0, self.context :], dtype=np.float64)) + 1e-12)
        prob = 1.0 / (1.0 + np.exp(-(level_db + 45.0) / 3.0))
        return [np.array([[prob]], dtype=np.float32), state + 1.0]


def make_acoustics(sample_rate: int = SR, **kwargs) -> VoiceAcoustics:
    vad = SileroVAD(FakeSileroSession(sample_rate), sample_rate=sample_rate)
    return VoiceAcoustics(vad, sample_rate=sample_rate, **kwargs)


def harmonic(f0: float, seconds: float, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(round(seconds * sr)) / sr
    return (amp / 2 * sum(np.sin(2 * np.pi * k * f0 * t + 0.3 * k) / k for k in range(1, 11))).astype(np.float32)


def silence(seconds: float, sr: int = SR) -> np.ndarray:
    return np.zeros(round(seconds * sr), dtype=np.float32)


def speechlike() -> np.ndarray:
    noise = (0.05 * np.random.default_rng(0).standard_normal(SR // 4)).astype(np.float32)
    return np.concatenate([silence(0.3), harmonic(140, 0.6), silence(0.1), harmonic(190, 0.5), noise, silence(0.5)])


def run(acoustics: VoiceAcoustics, pcm, chunk: int | None = None):
    rows, spans = [], []
    step = len(pcm) if chunk is None else chunk
    for i in range(0, len(pcm), step):
        r, s = acoustics.push(pcm[i : i + step])
        rows += r
        spans += s
    return rows, spans + acoustics.flush()


@pytest.mark.parametrize("sample_rate", [16000, 8000])
def test_golden_raw_int16_bytes_sawtooth_is_exactly_160hz(sample_rate: int) -> None:
    period = sample_rate // 160  # integer period: the true F0 is exactly 160 Hz
    pcm = ((np.arange(sample_rate) % period) * (60_000 // period) - 30_000).astype("<i2")
    rows, _ = make_acoustics(sample_rate).push(pcm.tobytes())
    expected_db = 10.0 * np.log10(np.mean((pcm[:period] / 32768.0) ** 2))
    assert len(rows) == 96 and rows[0]["pts_us"] == 50_000 and rows[0]["step_idx"] == 5
    for row in rows:
        assert abs(row["f0_hz"] - 160.0) <= 0.05
        assert row["periodicity"] >= 0.99
        assert abs(row["rms_dbfs"] - expected_db) <= 0.02


@pytest.mark.parametrize("f0", [70.0, 150.0, 330.0, 500.0])
def test_yin_tracks_harmonic_voices(f0: float) -> None:
    rows, _ = make_acoustics().push(harmonic(f0, 0.5))
    assert rows and all(r["f0_hz"] is not None and abs(r["f0_hz"] / f0 - 1.0) < 0.005 for r in rows)
    assert min(r["periodicity"] for r in rows) > 0.95


def test_f0_stays_inside_the_searched_band_for_out_of_band_tones() -> None:
    t = np.arange(SR) / SR
    tones = (
        0.3 * np.clip(4 * np.sin(2 * np.pi * 56.8 * t), -1, 1),  # period just past tau_max (was reported as 0.77 Hz)
        0.3 * np.sign(np.sin(2 * np.pi * 638.8 * t)),  # period just under tau_min (was reported as 749-843 Hz)
        0.3 * np.sin(2 * np.pi * 45.0 * t),
        0.3 * np.sin(2 * np.pi * (30 * t + 485 * t**2)),  # 30 -> 1000 Hz chirp
    )
    for pcm in tones:
        rows, _ = make_acoustics().push(pcm.astype(np.float32))
        f0 = [r["f0_hz"] for r in rows if r["f0_hz"] is not None]
        assert all(59.0 < f < 630.0 for f in f0), (min(f0, default=None), max(f0, default=None))


def test_noise_silence_and_dc_offset_never_produce_f0() -> None:
    noise, _ = make_acoustics().push((0.1 * np.random.default_rng(1).standard_normal(SR)).astype(np.float32))
    assert all(r["f0_hz"] is None for r in noise) and max(r["periodicity"] for r in noise) < 0.5
    quiet, _ = make_acoustics().push(silence(0.5))
    assert all(r["f0_hz"] is None and r["periodicity"] == 0.0 and r["rms_dbfs"] == -120.0 for r in quiet)
    dc, _ = make_acoustics().push(np.full(SR // 2, 0.2, dtype=np.float32))
    assert all(r["f0_hz"] is None and r["periodicity"] == 0.0 for r in dc)


def test_chunk_invariance_is_bit_identical() -> None:
    pcm = speechlike()
    reference = run(make_acoustics(), pcm)
    assert run(make_acoustics(), pcm, chunk=160) == reference
    assert run(make_acoustics(), pcm, chunk=1) == reference
    rng, acoustics, rows, spans, i = np.random.default_rng(7), make_acoustics(), [], [], 0
    while i < pcm.size:
        n = int(rng.integers(1, 3000))
        r, s = acoustics.push(pcm[i : i + n])
        rows, spans, i = rows + r, spans + s, i + n
    assert (rows, spans + acoustics.flush()) == reference
    pcm16 = np.round(pcm * 32767).astype("<i2")
    reference16 = run(make_acoustics(), pcm16)
    assert run(make_acoustics(), pcm16.tobytes(), chunk=1001) == reference16  # odd packets split samples in half
    assert run(make_acoustics(), bytearray(pcm16.tobytes()), chunk=7) == reference16
    assert run(make_acoustics(), pcm16.astype(">i2")) == reference16  # big-endian int16 decodes identically
    assert make_acoustics().push(memoryview(pcm))[0] == reference[0]  # a float32 memoryview keeps its format
    acoustics = make_acoustics()
    acoustics.push(b"\x01")
    with pytest.raises(ValueError, match="half of an int16 sample"):
        acoustics.push(np.zeros(160, dtype=np.int16))


def test_causal_prefix_invariance_under_future_mutation() -> None:
    pcm = speechlike()
    rows, spans = make_acoustics().push(pcm)
    rng = np.random.default_rng(3)
    for cutoff_us in (437_000, 1_000_000, 1_234_567, 1_800_000):
        mutated = pcm.copy()
        cut = -(-cutoff_us * SR // 1_000_000)  # first sample at or after the cutoff
        mutated[cut:] = (0.3 * rng.standard_normal(mutated.size - cut)).astype(np.float32)
        m_rows, m_spans = make_acoustics().push(mutated)
        assert [r for r in m_rows if r["pts_us"] <= cutoff_us] == [r for r in rows if r["pts_us"] <= cutoff_us]
        assert [s for s in m_spans if s.end_us <= cutoff_us] == [s for s in spans if s.end_us <= cutoff_us]
        assert any(a != b for a, b in zip(m_rows, rows, strict=True))  # the future mutation was visible


def test_clause_cadence_and_silence_spans_golden() -> None:
    pcm = np.concatenate(
        [silence(0.3), harmonic(140, 0.6), silence(0.1), harmonic(190, 0.5), silence(0.5), harmonic(240, 0.4), silence(0.3)]
    )
    rows, spans = run(make_acoustics(track_id="spk_a"), pcm)
    # Transitions are stamped at the end of the 32 ms VAD chunk that decided them; the 64 ms pause stays in-clause.
    assert [(s.start_us, s.end_us) for s in spans] == [(0, 320_000), (960_000, 1_024_000), (1_536_000, 2_016_000), (2_432_000, 2_700_000)]
    assert {(s.reason, s.modality, s.track_id, s.target_column) for s in spans} == {("SILENCE", "audio", "spk_a", "f0_hz")}
    at = {r["pts_us"]: r for r in rows}
    assert (at[1_000_000]["clause_us"], at[1_000_000]["pause_us"], at[1_000_000]["in_speech"]) == (680_000, 40_000, False)
    assert (at[1_730_000]["clause_count"], at[1_730_000]["clause_us"], at[1_730_000]["pause_us"]) == (0, 1_410_000, 194_000)
    assert (at[1_740_000]["clause_count"], at[1_740_000]["clause_us"]) == (1, 0)
    assert at[2_640_000]["clause_count"] == 2 and rows[-1]["pts_us"] == 2_700_000
    assert all(r["in_speech"] == (r["speech_prob"] >= 0.5) for r in rows if r["speech_prob"] >= 0.5 or r["speech_prob"] < 0.35)


class TenMsVAD:
    """10 ms loudness VAD (chunks aligned with the step grid): P(speech) = 1 for any non-silent chunk."""

    sample_rate, chunk_samples = SR, 160

    def __call__(self, chunk: np.ndarray) -> float:
        return 1.0 if np.abs(chunk).max() > 0.0 else 0.0

    def reset(self) -> None:
        pass


def test_pause_of_exactly_the_clause_threshold_closes_the_clause() -> None:
    pcm = np.concatenate([silence(0.2), harmonic(150, 0.3), silence(0.2), harmonic(150, 0.3), silence(0.1)])
    rows, spans = run(VoiceAcoustics(TenMsVAD()), pcm)
    assert [(s.start_us, s.end_us) for s in spans] == [(0, 210_000), (510_000, 710_000), (1_010_000, 1_100_000)]
    at = {r["pts_us"]: r for r in rows}
    assert at[700_000]["clause_count"] == 0 and (at[710_000]["clause_count"], at[710_000]["clause_us"]) == (1, 0)
    assert rows[-1]["clause_count"] == 1  # the trailing 90 ms pause does not close the second clause


def test_numpy_typed_configuration_is_coerced_and_validated() -> None:
    class NumpyVAD(TenMsVAD):
        sample_rate, chunk_samples = np.int64(SR), np.int64(512)

    acoustics = VoiceAcoustics(NumpyVAD(), sample_rate=np.int64(SR), track_id=np.int64(2), start_us=np.int64(0))
    rows, spans = run(acoustics, speechlike())
    json.dumps([rows, [s.to_dict() for s in spans]], allow_nan=False)  # no numpy scalars leak into events
    assert type(rows[0]["track_id"]) is int and type(rows[0]["pause_us"]) is int

    class ZeroChunkVAD(TenMsVAD):
        chunk_samples = 0

    with pytest.raises(ValueError, match="chunk_samples"):
        VoiceAcoustics(ZeroChunkVAD())


def test_errors_and_flush_close_the_stream_until_reset() -> None:
    class FlakyVAD(TenMsVAD):
        calls = 0

        def __call__(self, chunk: np.ndarray) -> float:
            self.calls += 1
            if self.calls == 30:
                raise RuntimeError("transient VAD failure")
            return super().__call__(chunk)

    acoustics = VoiceAcoustics(FlakyVAD())
    with pytest.raises(RuntimeError, match="transient"):
        acoustics.push(speechlike())
    with pytest.raises(RuntimeError, match="reset"):  # partial state is never reused silently
        acoustics.push(speechlike())
    acoustics.reset()
    assert run(acoustics, speechlike()) == run(VoiceAcoustics(TenMsVAD()), speechlike())
    with pytest.raises(RuntimeError, match="flushed"):
        acoustics.push(silence(0.1))
    with pytest.raises(RuntimeError, match="flushed"):
        acoustics.flush()
    with pytest.raises(ValueError, match="multiple of STEP_US"):
        acoustics.reset(start_us=12_345)


def test_silero_runner_threads_context_and_state_and_resets() -> None:
    session = FakeSileroSession()
    vad = SileroVAD(session)
    a = np.linspace(-0.5, 0.5, 512, dtype=np.float32)
    vad(a)
    vad(-a)
    (x1, s1), (x2, s2) = session.calls
    assert not x1[0, :64].any() and np.array_equal(x1[0, 64:], a) and not s1.any()
    assert np.array_equal(x2[0, :64], a[-64:]) and np.array_equal(s2, s1 + 1.0)  # 64-sample context + recurrent state
    vad.reset()
    vad(a)
    assert np.array_equal(session.calls[2][0], x1) and not session.calls[2][1].any()
    with pytest.raises(ValueError, match="exactly 512"):
        vad(np.zeros(100, dtype=np.float32))
    assert SileroVAD(FakeSileroSession(8000), sample_rate=8000).chunk_samples == 256


def test_latency_p99_under_3ms_per_10ms_push() -> None:
    pcm = np.tile(speechlike(), 2)
    acoustics = make_acoustics()
    acoustics.push(pcm[:1600])  # warm FFT plan caches
    timings = []
    gc.disable()
    try:
        for i in range(1600, pcm.size - 160, 160):
            t0 = time.perf_counter()
            acoustics.push(pcm[i : i + 160])
            timings.append(time.perf_counter() - t0)
    finally:
        gc.enable()
    assert np.percentile(timings, 99) * 1e3 < 3.0


def test_rows_are_json_ready_and_match_declared_columns() -> None:
    rows, _ = make_acoustics(track_id=3).push(speechlike())
    names = [c.name for c in COLUMNS]
    assert all(list(r) == [*names[:2], "track_id", *names[2:]] for r in rows)
    json.dumps(rows, allow_nan=False)
    assert all(r["pts_us"] == r["step_idx"] * STEP_US for r in rows)
    assert [r["step_idx"] for r in rows] == list(range(5, 5 + len(rows)))
    flags = [c.to_dict() for c in COLUMNS if c.kind == "flag"]
    assert flags == [{"name": "in_speech", "kind": "flag", "unit": "unitless", "backing_score_column": "speech_prob"}]


def test_reset_restarts_clock_and_state_exactly() -> None:
    pcm = speechlike()
    acoustics = make_acoustics()
    first = run(acoustics, pcm)
    acoustics.reset(start_us=7_000_000)
    rows, spans = run(acoustics, pcm)
    assert all(r["pts_us"] == r["step_idx"] * STEP_US for r in rows)  # one absolute grid: no step_idx collisions
    assert [{**r, "pts_us": r["pts_us"] - 7_000_000, "step_idx": r["step_idx"] - 700} for r in rows] == first[0]
    assert [(s.start_us - 7_000_000, s.end_us - 7_000_000) for s in spans] == [(s.start_us, s.end_us) for s in first[1]]


def test_rejects_unsupported_input_fail_closed() -> None:
    with pytest.raises(ValueError, match="resample upstream"):
        VoiceAcoustics(SileroVAD(FakeSileroSession()), sample_rate=44100)
    with pytest.raises(ValueError, match="VAD runs at"):
        VoiceAcoustics(SileroVAD(FakeSileroSession()), sample_rate=8000)
    acoustics = make_acoustics()
    with pytest.raises(ValueError, match="mono"):
        acoustics.push(np.zeros((160, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="NaN"):
        acoustics.push(np.full(160, np.nan, dtype=np.float32))
    with pytest.raises(TypeError, match="int16 or floating"):
        acoustics.push(np.zeros(160, dtype=np.int32))
    with pytest.raises(ValueError, match="start_us"):
        acoustics.reset(start_us=-1)

    class OutOfRangeVAD:
        sample_rate, chunk_samples = SR, 512

        def __call__(self, chunk: np.ndarray) -> float:
            return 1.5

        def reset(self) -> None:
            pass

    with pytest.raises(ValueError, match=r"P\(speech\)"):
        VoiceAcoustics(OutOfRangeVAD()).push(np.zeros(SR, dtype=np.float32))


def _vowel(f0: float, seconds: float, seed: int) -> np.ndarray:
    """Jittered glottal pulse train through three formant resonators with 4 Hz syllabic modulation."""
    rng, n = np.random.default_rng(seed), round(seconds * SR)
    y, pos = np.zeros(n), 0.0
    while pos < n:
        y[int(pos)] = 1.0
        pos += SR / (f0 * (1.0 + 0.01 * rng.standard_normal()))
    for fc, bw in ((700, 110), (1220, 120), (2600, 160)):
        r, th = np.exp(-np.pi * bw / SR), 2 * np.pi * fc / SR
        out, y1, y2 = np.zeros(n), 0.0, 0.0
        for i in range(n):
            y1, y2 = y[i] + 2 * r * np.cos(th) * y1 - r * r * y2, y1
            out[i] = y1
        y = out
    am = 0.6 + 0.4 * np.sin(2 * np.pi * 4 * np.arange(n) / SR)
    return (0.3 * y / np.abs(y).max() * am).astype(np.float32)


@pytest.mark.slow
def test_real_silero_v5_detects_speech_within_latency_budget() -> None:
    try:
        fetch("silero_vad_v5")  # ISOCUE_WEIGHTS_DIR (offline) or SHA-256-verified download
    except WeightsUnavailableError as exc:
        pytest.skip(f"Silero v5 weights unavailable: {exc}")
    floor = (0.001 * np.random.default_rng(9).standard_normal(round(3.4 * SR))).astype(np.float32)
    pcm = np.concatenate([silence(0.5), _vowel(130, 1.0, 1), silence(0.6), _vowel(200, 0.8, 2), silence(0.5)]) + floor
    acoustics, rows, timings = VoiceAcoustics(), [], []
    for i in range(0, pcm.size, 160):
        t0 = time.perf_counter()
        rows += acoustics.push(pcm[i : i + 160])[0]
        timings.append(time.perf_counter() - t0)
    assert np.percentile(timings[10:], 99) * 1e3 < 3.0
    prob = {r["pts_us"]: r["speech_prob"] for r in rows}
    assert np.mean([prob[t] for t in range(700_000, 1_400_000, STEP_US)]) > 0.8
    assert np.mean([prob[t] for t in range(1_700_000, 2_000_000, STEP_US)]) < 0.2
    assert rows[-1]["clause_count"] == 2
    assert VoiceAcoustics().push(pcm)[0] == rows  # chunk-invariant with the real recurrent model
