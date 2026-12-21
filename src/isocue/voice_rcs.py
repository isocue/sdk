"""`voice.rcs_expressive.v1` (`isocue-voice-rcs`): the canonical streaming runner for the exported ONNX step graph.

Contrastive word stress, laughter (quiet and overlapping included) and acoustic fillers: one probability per head
every 10 ms, causal (lookahead 0), on CPU through ONNX Runtime, with zero disk I/O once the session is loaded.

The graph is the model's 10 ms step exactly as Isocue's exporter writes it: inputs `pcm` [1, hop] (float32 mono
PCM at the model's rate) and one float32 tensor per recurrent state; outputs `probs` [1, K] and `<state>_out` per
state, in the same order. The log-mel front-end is inside the graph, so this runner adds no preprocessing of its
own and every user of the file reads identical features. The file's metadata names the rest, and a file that
disagrees with it is refused at load time: `isocue.sample_rate`, `isocue.hop_samples`, `isocue.step_us` (10 ms),
`isocue.lookahead_us` (0), `isocue.outputs` (the heads, in `probs` order), `isocue.state` (the state inputs, in
order) and `isocue.producer_id`.

Rows are `tables@1` steps rows (`VoiceRCS.columns`) on the absolute grid `pts_us = step_idx * STEP_US`, stamped at
the end of the hop they were computed from: `<head>_prob` per head, rounded to 4 decimals. A stream starts from
zero state (silence before its first sample, as in training), so its first row comes one hop after `start_us`.
Released weights are pinned by SHA-256 in `isocue.weights.REGISTRY` under `WEIGHTS` and load with
`VoiceRCS.from_pretrained()`; any other session with the same I/O contract runs through `VoiceRCS(session)`.
"""

from __future__ import annotations

import operator
import re
from typing import Any

import numpy as np

from isocue import __version__
from isocue.audio import STEP_US, decode_pcm
from isocue.resample import Resampler
from isocue.stream import Column, TrackId
from isocue.weights import REGISTRY, WeightSpec, WeightsUnavailableError, onnx_session

PRODUCER_ID = "voice.rcs_expressive.v1"
MODEL_SLUG = "isocue-voice-rcs"
WEIGHTS = "voice_rcs_v1"  # registry key of the released INT8 graph (HF `isocue/isocue-voice-rcs` + R2 mirror)
HEADS = ("stress", "laugh", "filler")  # what v1 can carry; a given file may hold a subset (its metadata decides)
LOOKAHEAD_US = 0
RESET_ON = ("session_start", "track_change", "gap_gt_500ms")
LATENCY_BUDGET_MS_P99 = {"cpu_int8": 12.0}  # the model's CPU budget per 10 ms step; 15 ms end to end
PCM_INPUT, PROBS_OUTPUT = "pcm", "probs"
_NAME = re.compile(r"[a-z][a-z0-9_]*")


def load_session(weights: str | WeightSpec = WEIGHTS, *, threads: int = 1) -> Any:
    """CPU ONNX Runtime session over SHA-256-verified weights (registry key or `WeightSpec`; see `isocue.weights`)."""
    if weights == WEIGHTS and WEIGHTS not in REGISTRY:
        raise WeightsUnavailableError(
            f"isocue {__version__} pins no {MODEL_SLUG} weights yet: upgrade isocue once they are released, or pass "
            "a WeightSpec (filename, sha256, size, hf_repo, revision) for a file you trust"
        )
    return onnx_session(weights, threads=threads)


def _static_shape(arg: Any, what: str) -> tuple[int, ...]:
    if arg.type != "tensor(float)":
        raise ValueError(f"{what} '{arg.name}' must be float32, got {arg.type}")
    if not all(isinstance(d, int) and d > 0 for d in arg.shape):
        raise ValueError(f"{what} '{arg.name}' needs a static shape (one stream), got {arg.shape}")
    return tuple(arg.shape)


class VoiceRCS:
    """Stateful causal `isocue-voice-rcs` stream over one mono track (not thread-safe; streams may share a session).

    `push(pcm)` returns the rows of every 10 ms step the audio completed. `reset(start_us)` starts a new stream (a
    session start, track change or gap): zero state and the clock at `start_us`, which must sit on the 10 ms grid
    so one steps table stays uniform across segments. After an exception inside `push()` the instance refuses audio
    until `reset()` (fail closed: partial state is never reused).
    """

    def __init__(self, session: Any, *, track_id: TrackId = 0, start_us: int = 0) -> None:
        meta = dict(session.get_modelmeta().custom_metadata_map)

        def field(key: str) -> str:
            if key not in meta:
                raise ValueError(f"not an isocue streaming step graph: its metadata has no '{key}'")
            return meta[key]

        def whole(key: str) -> int:
            if not field(key).isdecimal():
                raise ValueError(f"metadata '{key}' must be a non-negative integer, got {meta[key]!r}")
            return int(meta[key])

        self.sample_rate, self.hop = whole("isocue.sample_rate"), whole("isocue.hop_samples")
        if whole("isocue.step_us") != STEP_US or self.hop * 1_000_000 != self.sample_rate * STEP_US:
            raise ValueError(f"the graph must step every {STEP_US} us: hop {self.hop} at {self.sample_rate} Hz")
        if whole("isocue.lookahead_us") != LOOKAHEAD_US:
            raise ValueError(f"causal graphs only (lookahead 0), got {meta['isocue.lookahead_us']} us")
        self.heads = tuple(field("isocue.outputs").split(","))
        states = tuple(field("isocue.state").split(","))
        for names, what in ((self.heads, "head"), (states, "state")):
            if len(set(names)) != len(names) or not all(_NAME.fullmatch(n) for n in names):
                raise ValueError(f"{what} names must be unique lowercase identifiers, got {names}")
        self.producer_id = field("isocue.producer_id")
        self.weights_sha256 = meta.get("isocue.weights_sha256")  # the checkpoint's identity, when the file has it
        inputs, outputs = session.get_inputs(), session.get_outputs()
        expected = ([PCM_INPUT, *states], [PROBS_OUTPUT, *(f"{s}_out" for s in states)])
        if ([i.name for i in inputs], [o.name for o in outputs]) != expected:
            raise ValueError(f"I/O must be {expected[0]} -> {expected[1]} (an isocue streaming step graph)")
        if _static_shape(inputs[0], "input") != (1, self.hop):
            raise ValueError(f"input 'pcm' must be [1, {self.hop}], got {inputs[0].shape}")
        declared = outputs[0].shape  # checked again at every step; a static declaration fails here already
        if all(isinstance(d, int) for d in declared) and tuple(declared) != (1, len(self.heads)):
            raise ValueError(f"output 'probs' is {declared}, but the metadata names {len(self.heads)} heads")
        self.session = session
        self.track_id = track_id if isinstance(track_id, str) else operator.index(track_id)
        self.columns = (
            Column("pts_us", "whole", "us"),
            Column("step_idx", "whole", "count"),
            *(Column(f"{head}_prob", "number", "prob", bounds=(0.0, 1.0)) for head in self.heads),
        )
        self._prob_columns = tuple(f"{head}_prob" for head in self.heads)
        self._outputs = expected[1]
        self._zero = {s.name: np.zeros(_static_shape(s, "state"), dtype=np.float32) for s in inputs[1:]}
        self.reset(start_us)

    @classmethod
    def from_pretrained(
        cls, weights: str | WeightSpec = WEIGHTS, *, threads: int = 1, track_id: TrackId = 0, start_us: int = 0
    ) -> VoiceRCS:
        """A stream over SHA-256-verified released weights (downloaded once into ~/.cache/isocue, or read from
        `ISOCUE_WEIGHTS_DIR` offline): fail closed on any size or hash mismatch."""
        return cls(load_session(weights, threads=threads), track_id=track_id, start_us=start_us)

    @property
    def clock_us(self) -> int:
        """End of the audio the emitted rows cover: the last row's `pts_us`, or `start_us` before the first."""
        return (self._base_step + self._steps) * STEP_US

    def reset(self, start_us: int = 0) -> None:
        """Zero the state and restart the clock at `start_us` (>= 0, on the 10 ms grid)."""
        start_us = operator.index(start_us)
        if start_us < 0 or start_us % STEP_US:
            raise ValueError(f"start_us must be >= 0 and a multiple of STEP_US={STEP_US}, got {start_us}")
        self._base_step, self._steps = start_us // STEP_US, 0
        self._feeds = dict(self._zero)  # read-only zeros; every step replaces the state with fresh outputs
        self._pending = np.zeros(0, dtype=np.float32)
        self._byte_tail = b""
        self._resampler: Resampler | None = None
        self._closed: str | None = None

    def push(self, pcm: Any, *, sample_rate: int | None = None, num_channels: int = 1) -> list[dict[str, Any]]:
        """Consume PCM contiguous with the previous push; return the rows of the 10 ms steps it completed.

        `pcm` is an int16 or float array, or int16 LE bytes split anywhere; by default mono at the model's rate.
        Live audio names its format instead: `num_channels` interleaved channels (whole frames per push) are
        averaged to mono, and `sample_rate` is converted with `isocue.resample.Resampler` (restarted if it changes).
        """
        if self._closed:
            raise RuntimeError(f"{self._closed}: call reset() before pushing more audio")
        rate = self.sample_rate if sample_rate is None else operator.index(sample_rate)
        channels = operator.index(num_channels)
        if rate <= 0 or channels < 1:
            raise ValueError(f"need a positive sample_rate and num_channels >= 1, got {sample_rate}, {num_channels}")
        samples, tail = decode_pcm(pcm, self._byte_tail)
        if channels > 1:
            if samples.size % channels:
                raise ValueError(f"interleaved PCM must hold whole frames of {channels} samples, got {samples.size}")
            samples = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
        self._byte_tail = tail
        try:
            if rate != self.sample_rate:
                if self._resampler is None or self._resampler.in_rate != rate:
                    self._resampler = Resampler(rate, self.sample_rate)
                samples = self._resampler(samples)
            else:
                self._resampler = None
            buf = np.concatenate((self._pending, samples)) if self._pending.size else samples
            n = buf.size // self.hop
            rows = [self._step(buf[k * self.hop : (k + 1) * self.hop]) for k in range(n)]
        except BaseException:
            self._closed = "push() raised mid-stream, leaving partial state"
            raise
        self._pending = buf[n * self.hop :].copy()
        return rows

    def _step(self, hop: np.ndarray) -> dict[str, Any]:
        self._feeds[PCM_INPUT] = hop.reshape(1, self.hop)
        probs, *state = self.session.run(self._outputs, self._feeds)
        if probs.shape != (1, len(self.heads)) or not ((probs >= 0.0) & (probs <= 1.0)).all():
            raise ValueError(f"the graph returned {probs!r}; expected {len(self.heads)} probabilities in [0, 1]")
        for name, value in zip(self._zero, state, strict=True):
            self._feeds[name] = value
        self._steps += 1
        step_idx = self._base_step + self._steps
        row: dict[str, Any] = {"pts_us": step_idx * STEP_US, "step_idx": step_idx, "track_id": self.track_id}
        for column, p in zip(self._prob_columns, probs[0].tolist(), strict=True):
            row[column] = round(p, 4)
        return row
