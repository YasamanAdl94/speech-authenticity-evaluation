"""Lightweight telephony-style channel stress testing."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt


def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate:
        return np.asarray(audio, dtype=np.float64).copy()
    common = gcd(source_rate, target_rate)
    return resample_poly(audio, target_rate // common, source_rate // common).astype(np.float64)


def telephony_bandpass(
    audio: np.ndarray,
    sample_rate: int,
    *,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    order: int = 6,
) -> np.ndarray:
    """Apply a speech-band Butterworth filter."""

    nyquist = sample_rate / 2.0
    if not 0.0 < low_hz < high_hz < nyquist:
        raise ValueError("band edges must satisfy 0 < low < high < Nyquist")
    sos = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="band", output="sos")
    values = np.asarray(audio, dtype=np.float64)
    try:
        return sosfiltfilt(sos, values)
    except ValueError:
        return sosfilt(sos, values)


def mulaw_roundtrip(audio: np.ndarray, *, levels: int = 256) -> np.ndarray:
    """Apply quantized mu-law companding and expansion.

    This is a deterministic stress-test approximation, not a bit-exact G.711
    packet codec or network simulator.
    """

    if levels < 2:
        raise ValueError("levels must be at least 2")
    mu = float(levels - 1)
    values = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    compressed = np.sign(values) * np.log1p(mu * np.abs(values)) / np.log1p(mu)
    quantized = np.rint((compressed + 1.0) * 0.5 * mu)
    restored = (2.0 * quantized / mu) - 1.0
    expanded = np.sign(restored) * np.expm1(np.abs(restored) * np.log1p(mu)) / mu
    return np.clip(expanded, -1.0, 1.0)


def simulate_telephony(
    audio: np.ndarray,
    source_rate: int,
    *,
    target_rate: int = 8000,
    apply_mulaw: bool = True,
) -> np.ndarray:
    """Resample, speech-band filter, and optionally apply mu-law companding."""

    output = resample_audio(np.asarray(audio, dtype=np.float64), source_rate, target_rate)
    output = telephony_bandpass(output, target_rate)
    if apply_mulaw:
        output = mulaw_roundtrip(output)
    return np.clip(output, -1.0, 1.0)


def simulate_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_rate: int = 8000,
    apply_mulaw: bool = True,
) -> dict[str, int | bool | str]:
    audio, source_rate = sf.read(input_path, always_2d=True, dtype="float64")
    mono = audio.mean(axis=1)
    output = simulate_telephony(
        mono,
        int(source_rate),
        target_rate=target_rate,
        apply_mulaw=apply_mulaw,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, output, target_rate, subtype="PCM_16")
    return {
        "input": str(input_path),
        "output": str(destination),
        "source_rate": int(source_rate),
        "target_rate": int(target_rate),
        "samples": int(output.size),
        "mulaw": bool(apply_mulaw),
    }

