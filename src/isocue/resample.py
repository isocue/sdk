"""Streaming sample-rate conversion for live mono PCM: polyphase windowed sinc, causal, chunk-invariant, pure numpy.

Live transports deliver whatever rate they negotiated (LiveKit 48 kHz, telephony 8 kHz, 24 or 44.1 kHz elsewhere),
while a kernel runs at its model's rate. `Resampler(in_rate, out_rate)` converts any integer ratio with the filter
design of FFmpeg's default `swr` resampler: a Kaiser-windowed sinc (beta 9) with 16 zero crossings on either side,
cut off at 0.97 of the output Nyquist frequency when downsampling and at the input Nyquist when upsampling
(48 kHz -> 16 kHz: flat to 6 kHz, -0.4 dB at 7 kHz, -4 dB at 7.6 kHz, -30 dB at 8.6 kHz, below -90 dB from
9.5 kHz, within 0.2 dB of swr through the transition band). Output sample k sits at input time k / out_rate and is
computed only from input samples at or before that time (zeros before the stream starts): the conversion is causal,
delays content by the filter's half-length (`delay_us`: about 1 ms from 48 or 44.1 kHz, 2 ms from 8 kHz), and
returns the same samples bit for bit however the input is chunked.
"""

from __future__ import annotations

import math
import operator

import numpy as np

ZERO_CROSSINGS = 16  # per side (swr filter_size 32)
CUTOFF = 0.97  # of the output Nyquist frequency when downsampling (swr's default cutoff)
KAISER_BETA = 9.0  # swr's default Kaiser beta
_MAX_TAPS = 1 << 20  # standard rates (8 to 352.8 kHz) need at most ~21k taps; near-coprime rates need megataps


class Resampler:
    """Stateful mono converter from `in_rate` to `out_rate` Hz; call it on consecutive chunks of one stream."""

    def __init__(self, in_rate: int, out_rate: int) -> None:
        self.in_rate, self.out_rate = operator.index(in_rate), operator.index(out_rate)
        if self.in_rate <= 0 or self.out_rate <= 0:
            raise ValueError(f"sample rates must be positive integers, got {in_rate} -> {out_rate}")
        common = math.gcd(self.in_rate, self.out_rate)
        self.up, self.down = self.out_rate // common, self.in_rate // common
        self._table: np.ndarray | None = None  # [phase, tap]: equal rates pass samples through unfiltered
        self.delay_us = 0.0
        if self.up != self.down:
            factor = min(self.out_rate * CUTOFF / self.in_rate, 1.0)  # cutoff over the input Nyquist (swr's rule)
            taps = math.ceil(2 * ZERO_CROSSINGS / factor)  # per phase: the input samples one output reads
            length = taps * self.up  # prototype at the common rate in_rate * up
            if length > _MAX_TAPS:
                raise ValueError(
                    f"{self.in_rate} -> {self.out_rate} Hz needs a {length:,}-tap filter; use standard rates"
                )
            fc = factor / (2 * self.up)  # cycles per sample at the common rate
            t = np.arange(length) - (length - 1) / 2
            prototype = 2 * fc * np.sinc(2 * fc * t) * np.kaiser(length, KAISER_BETA)
            prototype *= self.up / prototype.sum()  # unit DC gain per phase after zero-stuffing
            self._table = np.ascontiguousarray(prototype.reshape(taps, self.up).T)  # [p, j] = h[p + j * up]
            self._lags = np.arange(taps)
            self.delay_us = (length - 1) / 2 / (self.in_rate * self.up) * 1e6
        self.reset()

    def reset(self) -> None:
        """Forget the stream: the next sample is input sample 0, with silence before it."""
        self._consumed = 0  # input samples received
        self._emitted = 0  # output samples returned
        taps = 1 if self._table is None else self._table.shape[1]
        self._history = np.zeros(taps - 1)  # the newest taps - 1 input samples (float64)

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        """Convert the next chunk (1-D float PCM): returns every output sample whose newest input has arrived."""
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError(f"mono PCM only: pass a 1-D array, got shape {x.shape}")
        if self._table is None:
            return x.astype(np.float32)
        total = self._consumed + x.size
        end = -(-total * self.up // self.down)  # outputs k with k * down < total * up are complete
        k = np.arange(self._emitted, end, dtype=np.int64)
        newest, phase = np.divmod(k * self.down, self.up)  # newest input index of output k, and its filter phase
        window = np.concatenate((self._history, x))  # window[0] is input sample consumed - (taps - 1)
        rows = window[(newest - self._consumed + self._history.size)[:, None] - self._lags]
        out = np.einsum("kj,kj->k", rows, self._table[phase])
        self._history = window[window.size - self._history.size :]
        self._consumed, self._emitted = total, end
        return out.astype(np.float32)
