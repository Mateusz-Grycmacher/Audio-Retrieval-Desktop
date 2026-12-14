"""Sounds of a lecture hall: generated ones, CC0 clips, the room and the microphone (LLD §13.1)."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from numpy.typing import NDArray
from scipy import signal

Sound = NDArray[np.float64]
RATE = 22_050  # of the Piper voices


def lowpass(x: Sound, cutoff: float) -> Sound:
    return signal.sosfilt(signal.butter(2, cutoff, "lowpass", fs=RATE, output="sos"), x)


def bandpass(x: Sound, low: float, high: float) -> Sound:
    return signal.sosfilt(signal.butter(2, [low, high], "bandpass", fs=RATE, output="sos"), x)


def normalized(x: Sound) -> Sound:
    return x / (np.max(np.abs(x)) + 1e-9)


def place(track: Sound, sound: Sound, at_s: float) -> None:
    start = int(at_s * RATE)
    end = min(len(track), start + len(sound))
    if start < end:
        track[start:end] += sound[: end - start]


def overlaid(a: Sound, b: Sound, delay_s: float) -> Sound:
    total = np.zeros(max(len(a), len(b) + int(delay_s * RATE)))
    place(total, a, 0.0)
    place(total, b, delay_s)
    return total


def clip(path: Path, seconds: float | None = None) -> Sound:
    """A recorded clip; with `seconds`, the window of that length around its loudest place."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
    with av.open(str(path)) as source:
        parts = [
            part.to_ndarray().reshape(-1)
            for frame in source.decode(audio=0)
            for part in resampler.resample(frame)
        ]
        parts += [part.to_ndarray().reshape(-1) for part in resampler.resample(None)]
    x = np.concatenate(parts).astype(np.float64)
    if seconds is not None and len(x) > seconds * RATE:
        n = int(seconds * RATE)
        energy = np.convolve(x**2, np.ones(RATE // 10), "same")
        start = int(np.clip(np.argmax(energy) - n // 3, 0, len(x) - n))
        x = x[start : start + n]
    fade = min(int(0.08 * RATE), len(x) // 2)
    x[:fade] *= np.linspace(0, 1, fade)
    x[-fade:] *= np.linspace(1, 0, fade)
    return normalized(x)


def distant_clip(x: Sound, distance_m: float) -> Sound:
    """A clip carries the sound of its own room: only the level and the high tones change."""
    cutoff = float(np.interp(distance_m, [0.1, 2.0, 10.0], [9000, 5500, 3500]))
    return _gain(distance_m) * lowpass(x, cutoff)


def _gain(distance_m: float) -> float:
    return 0.35 / max(distance_m, 0.1) ** 0.6  # softened: a lecturer adapts the voice


class Hall:
    """One lecture hall; everything random in it comes from `rng`."""

    def __init__(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._response = self._impulse_response(0.9)

    def _impulse_response(self, rt60: float, seconds: float = 1.2) -> Sound:
        n = int(seconds * RATE)
        t = np.arange(n) / RATE
        tail = lowpass(self._rng.normal(0, 1, n) * np.exp(-6.9 * t / rt60), 4000)
        response = 0.25 * normalized(tail)
        response[0] = 1.0
        for delay_ms, gain in ((11, 0.5), (17, 0.35), (29, 0.3), (41, 0.2)):
            response[int(delay_ms * RATE / 1000)] += gain
        return response

    def at_distance(self, x: Sound, distance_m: float) -> Sound:
        """Quieter, duller and more reverberant the farther the microphone is."""
        dry = lowpass(x, float(np.interp(distance_m, [0.1, 2.0, 10.0], [9000, 4500, 2500])))
        wet = 0.5 * signal.fftconvolve(dry, self._response)[: len(x)]
        mix = float(np.interp(distance_m, [0.1, 1.0, 10.0], [0.08, 0.35, 0.85]))
        return _gain(distance_m) * ((1 - mix) * dry + mix * wet)

    def wobble(self, n: int, depth_db: float) -> Sound:
        """Slow changes of loudness: the speaker moves the microphone."""
        rng, t = self._rng, np.arange(n) / RATE
        slow = np.sin(2 * np.pi * rng.uniform(0.1, 0.25) * t + rng.uniform(0, 6))
        fast = np.sin(2 * np.pi * rng.uniform(0.3, 0.5) * t)
        return 10 ** (depth_db * (0.6 * slow + 0.4 * fast) / 20)

    def whisper(self, x: Sound) -> Sound:
        """Speech without a voice: the spectral envelope stays, the phase is random."""
        _, _, spectrum = signal.stft(x, RATE, nperseg=512)
        envelope = signal.lfilter([1.0], [1.0, -0.6], np.abs(spectrum), axis=0)
        phase = np.exp(2j * np.pi * self._rng.random(spectrum.shape))
        _, y = signal.istft(envelope * phase, RATE, nperseg=512)
        return normalized(bandpass(y, 800, 7000))[: len(x)] * np.max(np.abs(x))

    def knock(self, strength: float = 1.0) -> Sound:
        n = int(0.25 * RATE)
        x = self._rng.normal(0, 1, n) * _envelope(n, 0.001, self._rng.uniform(0.015, 0.04))
        b, a = signal.iirpeak(self._rng.uniform(150, 600), 4, fs=RATE)
        return strength * 0.6 * signal.lfilter(b, a, x)

    def cough(self) -> Sound:
        rng, parts = self._rng, []
        for _ in range(rng.integers(1, 4)):
            n = int(rng.uniform(0.18, 0.3) * RATE)
            burst = rng.normal(0, 1, n) * _envelope(n, 0.01, 0.07)
            voiced = _voice(np.full(n, rng.uniform(110, 180))) * _envelope(n, 0.02, 0.05) * 0.5
            parts.append(_formants(burst + voiced, [(500, 300), (1500, 400), (2800, 600)]))
            parts.append(np.zeros(int(rng.uniform(0.08, 0.2) * RATE)))
        return normalized(np.concatenate(parts))

    def throat_clear(self) -> Sound:
        rng = self._rng
        n = int(rng.uniform(0.5, 0.8) * RATE)
        t = np.arange(n) / RATE
        rattle = 1 + 0.8 * np.sin(2 * np.pi * rng.uniform(25, 40) * t)
        noise = rng.normal(0, 1, n) * rattle * _envelope(n, 0.08, 0.25)
        voiced = _voice(np.linspace(140, 110, n)) * 0.4 * _envelope(n, 0.1, 0.2)
        return normalized(_formants(noise + voiced, [(400, 300), (1100, 400)]))

    def room_tone(self, n: int) -> Sound:
        """Ventilation, mains hum and noise."""
        pink = signal.lfilter(
            [0.049922, -0.095993, 0.050612, -0.004408],
            [1, -2.494956, 2.017265, -0.522189],
            self._rng.normal(0, 1, n),
        )
        rumble = lowpass(self._rng.normal(0, 1, n), 120)
        t = np.arange(n) / RATE
        hum = np.sin(2 * np.pi * 50 * t) + 0.3 * np.sin(2 * np.pi * 150 * t)
        return 0.004 * pink / np.std(pink) + 0.003 * rumble / np.std(rumble) + 0.0015 * hum


def _envelope(n: int, attack_s: float, decay_s: float) -> Sound:
    t = np.arange(n) / RATE
    return np.minimum(t / attack_s, 1.0) * np.exp(-np.maximum(t - attack_s, 0) / decay_s)


def _formants(x: Sound, peaks: list[tuple[float, float]]) -> Sound:
    out = np.zeros_like(x)
    for frequency, width in peaks:
        b, a = signal.iirpeak(frequency, frequency / width, fs=RATE)
        out += signal.lfilter(b, a, x)
    return out


def _voice(pitch: Sound) -> Sound:
    """A voiced source that follows the pitch."""
    return lowpass(2 * (np.cumsum(pitch / RATE) % 1.0) - 1, 3500)
