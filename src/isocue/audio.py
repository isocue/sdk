"""`voice.acoustics.v1`: causal streaming acoustics on raw mono PCM (lookahead 0, <3 ms CPU p99 per 10 ms step).

Every 10 ms step yields one `tables@1` steps row (`COLUMNS`) on the absolute pts grid `pts_us = step_idx * STEP_US`
(steps-table `origin_us = 0`, `step_us = STEP_US`; `pts_us` is the end of the row's hop):
  rms_dbfs      level of the newest 25 ms in dBFS (digital-silence floor -120)
  f0_hz         YIN F0 (lag search 60-615 Hz, CMNDF threshold 0.15, parabolic refinement); None when unvoiced or
                when the period lies outside the searched band
  periodicity   1 - min CMNDF over the band, in [0, 1]: threshold-free voicing score beside the f0 cut
  speech_prob   latest pluggable-VAD posterior to 4 decimals (Silero v5 ONNX by default, one per 32 ms chunk)
  in_speech     VAD hysteresis of speech_prob (on >= 0.5, off < 0.35)
  pause_us      elapsed non-speech time (0 while speaking)
  clause_us     elapsed time of the open clause (its speech plus pauses shorter than 200 ms), 0 between clauses
  clause_count  completed clauses (>= 100 ms of speech closed by a >= 200 ms pause)
A row stamped `pts_us` depends only on samples before `pts_us`, and rows are bit-identical however the PCM is
chunked. VAD transitions are stamped at the end of the chunk that decided them; non-speech intervals are emitted
as `SILENCE` unread spans scoped to `f0_hz`.
"""

from __future__ import annotations

import math
import operator
from typing import Any, Protocol

import numpy as np

from isocue.stream import Column, TrackId, UnreadSpan
from isocue.weights import onnx_session

PRODUCER_ID = "voice.acoustics.v1"
PRODUCER_VERSION = "1.0.0"
SAMPLE_RATES = (8000, 16000)
STEP_US = 10_000
LOOKAHEAD_US = 0
RESET_ON = ("session_start", "track_change", "gap_gt_500ms")
LATENCY_BUDGET_MS_P99 = {"cpu_fp32": 3.0}
F0_MIN_HZ, F0_MAX_HZ = 60.0, 600.0
YIN_WINDOW_US = 25_000
YIN_THRESHOLD = 0.15
VAD_ON, VAD_OFF = 0.5, 0.35
CLAUSE_PAUSE_US = 200_000
MIN_CLAUSE_SPEECH_US = 100_000
RMS_FLOOR_DBFS = -120.0
_SILENT_AC_POWER = 1e-10  # below -100 dBFS of AC power the frame is digital silence: no F0 attempted

COLUMNS = (
    Column("pts_us", "whole", "us"),
    Column("step_idx", "whole", "count"),
    Column("rms_dbfs", "number", "db"),
    Column("f0_hz", "number", "hz"),
    Column("periodicity", "number", "ratio", bounds=(0.0, 1.0)),
    Column("speech_prob", "number", "prob", bounds=(0.0, 1.0)),
    Column("in_speech", "flag", "unitless", backing_score_column="speech_prob"),
    Column("pause_us", "whole", "us"),
    Column("clause_us", "whole", "us"),
    Column("clause_count", "whole", "count"),
)


class VADRunner(Protocol):
    """Pluggable VAD: consumes exactly `chunk_samples` float32 samples per call and returns P(speech) in [0, 1]."""

    sample_rate: int
    chunk_samples: int

    def __call__(self, chunk: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class SileroVAD:
    """Silero VAD v5 ONNX runner (MIT weights, SHA-256 pinned): 512-sample chunks at 16 kHz, 256 at 8 kHz.

    `session` is any object with ONNX Runtime's `run(output_names, feeds)`; by default the verified
    `silero_vad_v5` weights are fetched and loaded on CPU.
    """

    def __init__(self, session: Any = None, *, sample_rate: int = 16000) -> None:
        if sample_rate not in SAMPLE_RATES:
            raise ValueError(f"Silero VAD supports {SAMPLE_RATES} Hz, got {sample_rate}")
        self.sample_rate = operator.index(sample_rate)
        self.chunk_samples = 512 if sample_rate == 16000 else 256
        self._context_samples = self.chunk_samples // 8  # 64 at 16 kHz, 32 at 8 kHz
        self._session = session if session is not None else onnx_session("silero_vad_v5")
        self._sr = np.array(sample_rate, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        x = np.concatenate((self._context, np.asarray(chunk, dtype=np.float32).reshape(1, -1)), axis=1)
        if x.shape[1] != self._context_samples + self.chunk_samples:
            raise ValueError(f"Silero VAD needs exactly {self.chunk_samples} samples per call")
        prob, self._state = self._session.run(["output", "stateN"], {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -self._context_samples :]
        return float(np.asarray(prob).reshape(-1)[0])


def _as_pcm(pcm: Any) -> np.ndarray:
    """Canonical PCM decode to float32: 16-bit ints (either byte order) / 32768, floats as-is; mono and finite."""
    arr = np.asarray(pcm)
    if arr.ndim != 1:
        raise ValueError(f"mono PCM only: pass a 1-D array (select or mix channels upstream), got shape {arr.shape}")
    if arr.dtype.kind == "i" and arr.dtype.itemsize == 2:
        return arr.astype(np.float32) / np.float32(32768.0)
    if arr.dtype.kind != "f":
        raise TypeError(f"PCM must be int16 or floating point, got {arr.dtype}")
    out = arr.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("PCM contains NaN/inf samples")
    return out


def decode_pcm(pcm: Any, pending: bytes = b"") -> tuple[np.ndarray, bytes]:
    """The sdk kernels' PCM decode: `(float32 samples, bytes still pending)`.

    int16 or float arrays decode as in `_as_pcm`; `bytes`/`bytearray` (or a byte `memoryview`) are int16 LE samples
    split anywhere, so half a sample waits in `pending` for the next chunk. A typed `memoryview` keeps its format.
    """
    if isinstance(pcm, memoryview) and pcm.format in ("B", "b", "c"):
        pcm = pcm.tobytes()
    if isinstance(pcm, (bytes, bytearray)):
        raw = pending + bytes(pcm)
        whole = len(raw) - len(raw) % 2
        return _as_pcm(np.frombuffer(raw[:whole], dtype="<i2")), raw[whole:]
    if pending:
        raise ValueError("half of an int16 sample is pending from the previous bytes chunk: keep pushing bytes")
    return _as_pcm(pcm), b""


class VoiceAcoustics:
    """Stateful causal `voice.acoustics.v1` extractor for one mono track (not thread-safe).

    `push(pcm)` returns `(rows, unread)`: the steps rows finalized by this chunk and the SILENCE spans it closed.
    `flush()` ends the stream, closing the open SILENCE span. `reset(start_us)` starts a new stream or a segment
    after a discontinuity; `start_us` must sit on the 10 ms grid so one steps table stays uniform across segments.
    After `flush()` or an exception inside `push()`, the instance refuses audio until `reset()` (fail closed).
    """

    def __init__(
        self, vad: VADRunner | None = None, *, sample_rate: int = 16000, track_id: TrackId = 0, start_us: int = 0
    ) -> None:
        sample_rate = operator.index(sample_rate)
        if sample_rate not in SAMPLE_RATES:
            raise ValueError(f"voice.acoustics.v1 accepts {SAMPLE_RATES} Hz mono PCM (resample upstream), got {sample_rate}")
        self.vad = vad if vad is not None else SileroVAD(sample_rate=sample_rate)
        if operator.index(self.vad.sample_rate) != sample_rate:
            raise ValueError(f"VAD runs at {self.vad.sample_rate} Hz but the stream is {sample_rate} Hz")
        self._chunk = operator.index(self.vad.chunk_samples)
        if self._chunk < 1:
            raise ValueError(f"VAD chunk_samples must be >= 1, got {self._chunk}")
        self.sample_rate = sample_rate
        self.track_id = track_id if isinstance(track_id, str) else operator.index(track_id)
        self._hop = sample_rate * STEP_US // 1_000_000
        self._win = sample_rate * YIN_WINDOW_US // 1_000_000
        self._tau_min = int(sample_rate / F0_MAX_HZ)
        self._tau_max = math.ceil(sample_rate / F0_MIN_HZ)
        self._frame = self._win + self._tau_max + 1  # samples behind d(tau) for tau in [0, tau_max + 1]
        self._nfft = 1 << (self._frame - 1).bit_length()
        # First row once both the YIN frame and the first VAD chunk are complete (50 ms with Silero).
        self._first_step = math.ceil(max(self._frame, self._chunk) / self._hop)
        self.reset(start_us)

    def reset(self, start_us: int = 0) -> None:
        """Forget all state (VAD, sample history, cadence) and restart the clock at `start_us` (>= 0, on the grid)."""
        start_us = operator.index(start_us)
        if start_us < 0 or start_us % STEP_US:
            raise ValueError(f"start_us must be >= 0 and a multiple of STEP_US={STEP_US} (rows sit on the pts grid), got {start_us}")
        self.vad.reset()
        self._start_us = self._change_us = self._last_us = start_us
        self._base_step = start_us // STEP_US
        self._pending = np.zeros(0, dtype=np.float32)
        self._byte_tail = b""
        self._history = np.zeros(self._frame, dtype=np.float32)
        self._vad_buf = np.zeros(0, dtype=np.float32)
        self._vad_chunks = self._step = 0
        self._speech_prob = 0.0
        self._in_speech = False
        self._clause_start_us: int | None = None
        self._clause_speech_us = self._clause_count = 0
        self._closed: str | None = None

    def push(self, pcm: Any) -> tuple[list[dict[str, Any]], list[UnreadSpan]]:
        """Consume mono PCM contiguous with the previous push: int16/float arrays, or int16 LE bytes split anywhere."""
        if self._closed:
            raise RuntimeError(f"{self._closed}: call reset() before pushing more audio")
        samples = self._decode(pcm)
        buf = np.concatenate((self._pending, samples)) if self._pending.size else samples
        rows: list[dict[str, Any]] = []
        unread: list[UnreadSpan] = []
        hop = self._hop
        n_hops = buf.size // hop
        try:
            for k in range(n_hops):
                new = buf[k * hop : (k + 1) * hop]
                self._history = np.concatenate((self._history[hop:], new))
                self._feed_vad(new, unread)
                self._step += 1
                if self._step >= self._first_step:
                    rows.append(self._row())
        except BaseException:
            self._closed = "push() raised mid-stream, leaving partial state"
            raise
        self._pending = buf[n_hops * hop :].copy()
        return rows, unread

    def flush(self) -> list[UnreadSpan]:
        """End the stream: close the open SILENCE span at the last row (a trailing partial hop or byte is dropped)."""
        if self._closed:
            raise RuntimeError(f"{self._closed}: call reset() first")
        self._closed = "stream already flushed"
        if self._in_speech or self._last_us <= self._change_us:
            return []
        return [UnreadSpan(self._change_us, self._last_us, "SILENCE", "audio", self.track_id, "f0_hz")]

    def _decode(self, pcm: Any) -> np.ndarray:
        samples, self._byte_tail = decode_pcm(pcm, self._byte_tail)  # a sample split across chunks waits
        return samples

    def _feed_vad(self, new: np.ndarray, unread: list[UnreadSpan]) -> None:
        self._vad_buf = np.concatenate((self._vad_buf, new))
        n = self._chunk
        while self._vad_buf.size >= n:
            chunk, self._vad_buf = self._vad_buf[:n], self._vad_buf[n:]
            prob = float(self.vad(chunk))
            if not 0.0 <= prob <= 1.0:
                raise ValueError(f"VAD returned {prob}; expected P(speech) in [0, 1]")
            prob = round(prob, 4)  # quantize first: in_speech is exactly re-derivable from the emitted speech_prob
            self._vad_chunks += 1
            decided_us = self._start_us + self._vad_chunks * n * 1_000_000 // self.sample_rate
            self._speech_prob = prob
            if not self._in_speech and prob >= VAD_ON:
                unread.append(UnreadSpan(self._change_us, decided_us, "SILENCE", "audio", self.track_id, "f0_hz"))
                if self._clause_start_us is not None and decided_us - self._change_us >= CLAUSE_PAUSE_US:
                    self._close_clause()  # the pause reached the threshold exactly as speech resumed
                self._in_speech, self._change_us = True, decided_us
                if self._clause_start_us is None:
                    self._clause_start_us = decided_us
            elif self._in_speech and prob < VAD_OFF:
                self._clause_speech_us += decided_us - self._change_us
                self._in_speech, self._change_us = False, decided_us

    def _close_clause(self) -> None:
        if self._clause_speech_us >= MIN_CLAUSE_SPEECH_US:  # shorter blips (clicks, coughs) close silently
            self._clause_count += 1
        self._clause_start_us, self._clause_speech_us = None, 0

    def _row(self) -> dict[str, Any]:
        step_idx = self._base_step + self._step
        t = step_idx * STEP_US
        x = self._history.astype(np.float64)
        mean_square = float(np.mean(x[-self._win :] ** 2))
        rms_dbfs = max(10.0 * math.log10(mean_square), RMS_FLOOR_DBFS) if mean_square > 0.0 else RMS_FLOOR_DBFS
        f0_hz, periodicity = self._yin(x)
        if not self._in_speech and self._clause_start_us is not None and t - self._change_us >= CLAUSE_PAUSE_US:
            self._close_clause()
        self._last_us = t
        return {
            "pts_us": t,
            "step_idx": step_idx,
            "track_id": self.track_id,
            "rms_dbfs": round(rms_dbfs, 2),
            "f0_hz": None if f0_hz is None else round(f0_hz, 2),
            "periodicity": round(periodicity, 4),
            "speech_prob": self._speech_prob,
            "in_speech": self._in_speech,
            "pause_us": 0 if self._in_speech else t - self._change_us,
            "clause_us": 0 if self._clause_start_us is None else t - self._clause_start_us,
            "clause_count": self._clause_count,
        }

    def _yin(self, x: np.ndarray) -> tuple[float | None, float]:
        """YIN (de Cheveigne & Kawahara 2002) over the frame ending now: (F0 or None, periodicity)."""
        if float(np.var(x)) < _SILENT_AC_POWER:  # YIN ignores DC, so gate on AC power (a stuck DC offset is silent)
            return None, 0.0
        win, tau_max, nfft = self._win, self._tau_max, self._nfft
        taus = np.arange(tau_max + 2)
        # d(tau) = sum_{j<W} (x[j] - x[j+tau])^2 = e(0) + e(tau) - 2 r(tau); r via one FFT cross-correlation.
        r = np.fft.irfft(np.fft.rfft(x, nfft) * np.conj(np.fft.rfft(x[:win], nfft)), nfft)[: tau_max + 2]
        csum = np.concatenate(([0.0], np.cumsum(x * x)))
        energy = csum[taus + win] - csum[taus]
        d = np.maximum(energy[0] + energy - 2.0 * r, 0.0)
        d[0] = 0.0
        cmndf = np.ones_like(d)
        cumulative = np.cumsum(d[1:])
        cmndf[1:] = d[1:] * taus[1:] / np.maximum(cumulative, np.finfo(np.float64).tiny)
        lo, hi = self._tau_min, tau_max
        search = cmndf[lo : hi + 1]
        periodicity = float(np.clip(1.0 - search.min(), 0.0, 1.0))
        below = np.flatnonzero(search < YIN_THRESHOLD)
        if below.size == 0:
            return None, periodicity
        tau = lo + int(below[0])
        rising = np.flatnonzero(np.diff(cmndf[tau : hi + 1]) >= 0.0)  # walk down to the dip's local minimum
        tau = tau + int(rising[0]) if rising.size else hi
        a, b, c = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
        if not a > b <= c:  # the dip keeps falling past the band edge: the period is outside the searched band
            return None, periodicity
        shift = 0.5 * (a - c) / (a - 2.0 * b + c)  # interior minimum: curvature > 0 and |shift| <= 0.5
        return float(self.sample_rate / (tau + shift)), periodicity
