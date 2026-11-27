"""Actual FFmpeg round trips, plus deterministic failure boundaries."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from unhertz.audio import Audio, read_audio, resample, write_audio
from unhertz.exceptions import UnhertzError


@pytest.fixture
def tone():
    time = np.arange(8000, dtype=np.float32) / 16000
    return Audio(np.stack([0.2 * np.sin(2 * np.pi * 440 * time)] * 2), 16000)


@pytest.fixture
def ffmpeg():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is not installed")


@pytest.mark.parametrize("format", ["wav", "flac", "mp3"])
def test_actual_codec_roundtrip(tmp_path, tone, ffmpeg, format):
    path = tmp_path / f"audio.{format}"
    assert write_audio(tone, path, format) == 1
    decoded = read_audio(path)
    assert decoded.sample_rate == tone.sample_rate
    assert decoded.samples.shape == tone.samples.shape
    tolerance = 0.02 if format == "mp3" else 2e-7
    np.testing.assert_allclose(decoded.samples, tone.samples, atol=tolerance)


def test_resample_preserves_duration_and_gain(tone, ffmpeg):
    converted = resample(tone, 44100)
    assert abs(converted.samples.shape[1] - 22050) <= 1
    assert converted.sample_rate == 44100
    assert abs(float(np.max(converted.samples)) - 0.2) < 0.002
    assert resample(tone, 16000) is tone


def test_resampling_does_not_add_latency(ffmpeg):
    samples = np.zeros((2, 4410), dtype=np.float32)
    samples[:, 2205] = 0.5
    original = Audio(samples, 44100)
    restored = resample(resample(original, 48000), 44100)
    assert np.argmax(np.abs(restored.samples[0])) == 2205
    assert abs(restored.samples.shape[1] - original.samples.shape[1]) <= 2


def test_mono_roundtrip(tmp_path, tone, ffmpeg):
    mono = Audio(tone.samples[:1], tone.sample_rate)
    path = tmp_path / "mono.wav"
    write_audio(mono, path, "wav")
    assert read_audio(path).samples.shape == mono.samples.shape


def test_clipping_uniform_gain(tmp_path, ffmpeg):
    audio = Audio(np.array([[2, -2, 0.25]], dtype=np.float32), 44100)
    path = tmp_path / "loud.wav"
    gain = write_audio(audio, path, "wav")
    assert 0.49 < gain < 0.5
    np.testing.assert_allclose(read_audio(path).samples, audio.samples * gain, atol=2e-7)


def test_no_overwrite_and_force(tmp_path, tone, ffmpeg):
    path = tmp_path / "existing.wav"
    path.write_bytes(b"keep me")
    with pytest.raises(UnhertzError, match="already exists"):
        write_audio(tone, path, "wav")
    assert path.read_bytes() == b"keep me"
    write_audio(tone, path, "wav", force=True)
    assert read_audio(path).samples.shape == tone.samples.shape
    assert not list(tmp_path.glob(".unhertz-*"))


def test_encoder_failure_cleans_temporary_output(tmp_path, tone, monkeypatch):
    def fail(*args, **kwargs):
        raise UnhertzError("encoder failed")

    monkeypatch.setattr("unhertz.audio._run", fail)
    with pytest.raises(UnhertzError, match="encoder failed"):
        write_audio(tone, tmp_path / "out.wav", "wav")
    assert list(tmp_path.iterdir()) == []


def test_empty_encoder_result_is_not_published(tmp_path, tone, monkeypatch, ffmpeg):
    monkeypatch.setattr("unhertz.audio._run", lambda *args, **kwargs: b"")
    with pytest.raises(UnhertzError, match="empty file"):
        write_audio(tone, tmp_path / "out.wav", "wav")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("damage", ["sample_rate", "channels", "duration", "nonfinite"])
def test_invalid_encoded_output_keeps_previous_file(tmp_path, tone, monkeypatch, ffmpeg, damage):
    path = tmp_path / "out.wav"
    path.write_bytes(b"previous output")
    if damage == "sample_rate":
        monkeypatch.setattr("unhertz.audio._probe", lambda path: (44100, 2))
    elif damage == "channels":
        monkeypatch.setattr("unhertz.audio._probe", lambda path: (16000, 1))
    else:

        def decode(path, destination):
            pcm = tone.samples.T.copy()
            if damage == "duration":
                pcm = pcm[:-1]
            else:
                pcm[0, 0] = np.inf
            pcm.tofile(destination)

        monkeypatch.setattr("unhertz.audio._decode_pcm", decode)
    with pytest.raises(UnhertzError, match="output.*not saved"):
        write_audio(tone, path, "wav", force=True)
    assert path.read_bytes() == b"previous output"
    assert not list(tmp_path.glob(".unhertz-*"))


def test_mp3_rejects_unsupported_rate_without_changing_it(tmp_path, tone):
    audio = Audio(tone.samples, 96000)
    with pytest.raises(UnhertzError, match="MP3 cannot preserve.*96000.*--format wav"):
        write_audio(audio, tmp_path / "out.mp3", "mp3")
    assert list(tmp_path.iterdir()) == []


def test_missing_ffmpeg(tmp_path, tone, monkeypatch):
    monkeypatch.setattr("unhertz.audio.shutil.which", lambda name: None)
    with pytest.raises(UnhertzError, match="Install FFmpeg"):
        write_audio(tone, tmp_path / "out.wav", "wav")
    assert list(tmp_path.iterdir()) == []


def test_invalid_audio(tmp_path, ffmpeg):
    path = tmp_path / "damaged.mp3"
    path.write_bytes(b"not audio")
    with pytest.raises(UnhertzError, match="ffprobe failed"):
        read_audio(path)


@pytest.mark.parametrize(
    "samples", [np.array([[np.nan]]), np.array([[np.inf]]), np.zeros((3, 5)), np.zeros((2, 0))]
)
def test_invalid_pcm(samples):
    with pytest.raises(UnhertzError):
        Audio(samples, 44100)


def test_atomic_no_clobber_race(tmp_path, tone, monkeypatch, ffmpeg):
    import os

    link = os.link
    path = tmp_path / "raced.wav"

    def race(source, destination):
        Path(destination).write_bytes(b"other writer")
        return link(source, destination)

    monkeypatch.setattr("unhertz.audio.os.link", race)
    with pytest.raises(UnhertzError, match="already exists"):
        write_audio(tone, path, "wav")
    assert path.read_bytes() == b"other writer"
    assert not list(tmp_path.glob(".unhertz-*"))
