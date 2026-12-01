"""Classical DSP on numpy (Tier 1): sine rendering of a MIDI structure,
FFT band filtering, delay reverb, and band analysis.

All rendering is deterministic and phase-continuous in absolute time,
so rendering the same structure in chunks and concatenating gives
exactly the same samples as rendering it in one pass. That property is
what the distributed engine proves.
"""

from __future__ import annotations

import math
import wave

import numpy as np


def midi_to_freq(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def render_range(structure: dict, start_sample: int, end_sample: int, sr: int) -> np.ndarray:
    """Render samples [start_sample, end_sample) of a MIDI structure.

    Sine synthesis with a short attack/release envelope. Phase uses
    absolute time, so chunk boundaries are seamless and chunked output
    equals direct output sample for sample.
    """
    n = end_sample - start_sample
    out = np.zeros(n, dtype=np.float64)
    if n <= 0:
        return out
    window_start = start_sample / sr
    window_end = end_sample / sr
    for track in structure["tracks"]:
        gain = {"melody": 0.5, "bass": 0.45, "pad": 0.18}.get(track["name"], 0.3)
        for note in track["notes"]:
            start = note["start"]
            end = start + note["duration"]
            if end <= window_start or start >= window_end:
                continue
            # Only touch the samples this note actually covers.
            lo = max(start_sample, int(math.floor(start * sr)))
            hi = min(end_sample, int(math.ceil(end * sr)))
            if hi <= lo:
                continue
            t = np.arange(lo, hi, dtype=np.float64) / sr
            freq = midi_to_freq(note["pitch"])
            velocity = note["velocity"] / 127.0
            phase = 2.0 * math.pi * freq * (t - start)
            attack = min(0.01, note["duration"] / 4.0)
            release = min(0.05, note["duration"] / 4.0)
            local = t - start
            env = np.where(local < attack, local / max(attack, 1e-9), 1.0)
            tail = end - t
            env = np.where(tail < release, np.maximum(tail, 0.0) / max(release, 1e-9), env)
            env = np.where((t < start) | (t >= end), 0.0, env)
            out[lo - start_sample:hi - start_sample] += gain * velocity * np.sin(phase) * env
    return out


def render(structure: dict, sr: int) -> np.ndarray:
    """Render a whole structure to mono float64 samples in [-1, 1]."""
    total = int(math.ceil(structure["duration_seconds"] * sr))
    audio = render_range(structure, 0, total, sr)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return audio


def band_edges(n_bands: int, sr: int) -> list[tuple[float, float]]:
    """Log-spaced band edges from 40 Hz to Nyquist."""
    edges = np.logspace(math.log10(40.0), math.log10(sr / 2.0), n_bands + 1)
    return [(float(edges[i]), float(edges[i + 1])) for i in range(n_bands)]


def fft_filter(audio: np.ndarray, sr: int, band_gains: list[float]) -> np.ndarray:
    """Apply per-band gains in the frequency domain.

    The spectrum is divided into len(band_gains) log-spaced bands and
    each band's FFT magnitudes are scaled by its gain. Gains are expected
    to be near 1.0; the quantum stage bounds them.
    """
    if len(band_gains) < 1:
        raise ValueError("band_gains must be non-empty")
    spectrum = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / sr)
    edges = band_edges(len(band_gains), sr)
    gains = np.ones_like(freqs)
    for i, (low, high) in enumerate(edges):
        mask = (freqs >= low) & (freqs < high)
        gains[mask] = band_gains[i]
    gains[freqs < edges[0][0]] = band_gains[0]
    gains[freqs >= edges[-1][1]] = band_gains[-1]
    return np.fft.irfft(spectrum * gains, n=audio.size)


def delay_reverb(audio: np.ndarray, sr: int, mix: float, delays: list[int]) -> np.ndarray:
    """Feed-forward delay reverb: the dry signal plus delayed copies.

    `delays` are in samples; each tap is attenuated by 0.5 ** (i + 1).
    The mix is clamped to [0, 1].
    """
    mix = max(0.0, min(1.0, mix))
    out = audio.copy()
    wet = np.zeros_like(audio)
    for i, delay in enumerate(delays):
        if delay <= 0 or delay >= audio.size:
            continue
        wet[delay:] += (0.5 ** (i + 1)) * audio[:-delay]
    return (1.0 - mix) * out + mix * (out + wet) / (1.0 + float(np.sum([0.5 ** (i + 1) for i in range(len(delays))])))


def band_rms(audio: np.ndarray, sr: int, n_bands: int) -> list[float]:
    """RMS per log-spaced band, for the A/B report."""
    spectrum = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(audio.size, d=1.0 / sr)
    edges = band_edges(n_bands, sr)
    result = []
    for low, high in edges:
        mask = (freqs >= low) & (freqs < high)
        result.append(float(np.sqrt(np.mean(spectrum[mask] ** 2))) if mask.any() else 0.0)
    return result


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0


def peak(audio: np.ndarray) -> float:
    return float(np.max(np.abs(audio))) if audio.size else 0.0


def write_wav(audio: np.ndarray, sr: int, path: str) -> str:
    """Write float64 mono audio in [-1, 1] as 16-bit PCM WAV (stdlib)."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    return path
