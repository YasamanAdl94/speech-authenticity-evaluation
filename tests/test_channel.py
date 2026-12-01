import numpy as np

from speech_auth_eval.channel import mulaw_roundtrip, resample_audio, simulate_telephony


def test_mulaw_is_bounded_and_deterministic() -> None:
    audio = np.linspace(-1.0, 1.0, 1000)
    first = mulaw_roundtrip(audio)
    second = mulaw_roundtrip(audio)

    assert np.array_equal(first, second)
    assert np.max(np.abs(first)) <= 1.0


def test_resample_changes_expected_length() -> None:
    audio = np.zeros(16000)
    output = resample_audio(audio, 16000, 8000)
    assert output.shape == (8000,)


def test_telephony_pipeline_returns_finite_audio() -> None:
    rate = 16000
    time = np.arange(rate, dtype=np.float64) / rate
    audio = 0.5 * np.sin(2 * np.pi * 440 * time)
    output = simulate_telephony(audio, rate)

    assert output.shape == (8000,)
    assert np.isfinite(output).all()
    assert np.max(np.abs(output)) <= 1.0

