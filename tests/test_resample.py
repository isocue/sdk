"""isocue.resample: chunk invariance, causality, passband and stopband, output clock and delay of the resampler."""

from __future__ import annotations

import numpy as np
import pytest

from isocue.resample import Resampler

RATES = [(48000, 16000), (44100, 16000), (24000, 16000), (8000, 16000), (11025, 16000)]


def tone(f: float, rate: int, seconds: float = 1.0, amp: float = 0.5) -> np.ndarray:
    return (amp * np.sin(2 * np.pi * f * np.arange(round(seconds * rate)) / rate)).astype(np.float32)


def level_db(y: np.ndarray, rate: int, amp: float = 0.5) -> float:
    steady = y[rate // 4 : -rate // 4]  # past the filter warm-up, before the end
    return float(20 * np.log10(np.sqrt(2) * np.std(steady) / amp + 1e-30))


@pytest.mark.parametrize(("in_rate", "out_rate"), RATES)
def test_any_chunking_is_bit_identical_and_on_the_output_clock(in_rate: int, out_rate: int) -> None:
    x = (0.3 * np.random.default_rng(5).standard_normal(in_rate)).astype(np.float32)
    whole = Resampler(in_rate, out_rate)(x)
    assert whole.dtype == np.float32 and whole.size == -(-x.size * out_rate // in_rate)  # ceil: every complete output
    rng, r, parts, i = np.random.default_rng(6), Resampler(in_rate, out_rate), [], 0
    while i < x.size:
        n = int(rng.integers(0, 700))  # empty chunks included
        parts.append(r(x[i : i + n]))
        i += n
    assert np.array_equal(np.concatenate(parts), whole)
    single = Resampler(in_rate, out_rate)
    assert np.array_equal(
        np.concatenate([single(x[j : j + 1]) for j in range(3001)]), whole[: -(-3001 * out_rate // in_rate)]
    )


@pytest.mark.parametrize(("in_rate", "out_rate"), RATES)
def test_output_depends_only_on_past_input(in_rate: int, out_rate: int) -> None:
    x = tone(300, in_rate)
    cut = in_rate // 2
    y = Resampler(in_rate, out_rate)(x)
    mutated = x.copy()
    mutated[cut:] = 0.9
    y2 = Resampler(in_rate, out_rate)(mutated)
    settled = -(-cut * out_rate // in_rate)  # outputs whose newest input is before the cut
    assert np.array_equal(y[:settled], y2[:settled]) and not np.array_equal(y[settled:], y2[settled:])


def test_downsampling_keeps_speech_band_and_rejects_aliases() -> None:
    for in_rate in (48000, 44100, 24000):
        r_db = [level_db(Resampler(in_rate, 16000)(tone(f, in_rate)), 16000) for f in (200, 1000, 4000, 6000)]
        assert max(abs(g) for g in r_db) < 0.01, r_db  # flat speech band
        assert -0.6 < level_db(Resampler(in_rate, 16000)(tone(7000, in_rate)), 16000) < -0.2  # swr-like edge
        for f in (9500, 11000):
            if f < in_rate / 2:
                assert level_db(Resampler(in_rate, 16000)(tone(f, in_rate)), 16000) < -85.0  # aliases removed


def test_upsampling_telephony_is_flat_and_suppresses_images() -> None:
    y = Resampler(8000, 16000)(tone(1000, 8000))
    assert abs(level_db(y, 16000)) < 0.01
    spectrum = np.abs(np.fft.rfft(y[4000:12000] * np.hanning(8000)))
    freqs = np.fft.rfftfreq(8000, 1 / 16000)
    image = spectrum[(freqs > 6900) & (freqs < 7100)].max()  # the 1 kHz tone's image at 8 kHz - 1 kHz
    assert 20 * np.log10(image / spectrum.max()) < -90.0


def test_delay_is_the_filter_half_length() -> None:
    r = Resampler(48000, 16000)
    impulse = np.zeros(4800, dtype=np.float32)
    impulse[2400] = 1.0  # at 50 ms
    y = r(impulse)
    peak_us = int(np.argmax(y)) / 16000 * 1e6
    assert 0.9 < r.delay_us / 1000 < 1.1 and abs(peak_us - (50_000 + r.delay_us)) <= 62.5  # one output sample
    assert Resampler(8000, 16000).delay_us == pytest.approx(1968.75)


def test_equal_rates_pass_through_and_bad_input_is_refused() -> None:
    x = tone(440, 16000)
    r = Resampler(16000, 16000)
    assert np.array_equal(r(x), x) and r.delay_us == 0.0
    with pytest.raises(ValueError, match="positive"):
        Resampler(0, 16000)
    with pytest.raises(ValueError, match="mono"):
        Resampler(48000, 16000)(np.zeros((10, 2)))
    with pytest.raises(ValueError, match="tap filter"):
        Resampler(48_001, 16_000)  # coprime rates would need a megatap prototype
    r = Resampler(48000, 16000)
    first = r(tone(500, 48000, 0.1))
    r.reset()
    assert np.array_equal(r(tone(500, 48000, 0.1)), first)
