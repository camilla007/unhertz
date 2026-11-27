"""Lossless PCM transport and safe FFmpeg file boundaries."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from unhertz.exceptions import UnhertzError


@dataclass(frozen=True)
class Audio:
    """Finite float32 PCM, shaped ``(channels, frames)`` at its native rate."""

    samples: np.ndarray
    sample_rate: int

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples, dtype=np.float32)
        if samples.ndim != 2 or samples.shape[0] not in (1, 2):
            raise UnhertzError("Audio must contain one or two channels in channels-first order.")
        if not samples.shape[1]:
            raise UnhertzError("Audio contains no samples.")
        if not np.isfinite(samples).all():
            raise UnhertzError("Audio contains NaN or infinite samples; processing stopped.")
        if not isinstance(self.sample_rate, int) or self.sample_rate <= 0:
            raise UnhertzError("Audio sample rate must be a positive integer.")
        object.__setattr__(self, "samples", samples)


def _program(name: str) -> str:
    program = shutil.which(name)
    if not program:
        raise UnhertzError(
            f"{name} is missing. Install FFmpeg and ensure ffmpeg and ffprobe are on PATH."
        )
    return program


def _run(arguments: list[str], data: bytes | None = None) -> bytes:
    try:
        result = subprocess.run(arguments, input=data, capture_output=True, check=False)
    except OSError as exc:
        raise UnhertzError(f"Could not run {Path(arguments[0]).name}: {exc}") from exc
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-2000:]
        raise UnhertzError(f"{Path(arguments[0]).name} failed: {detail or 'unknown decoder error'}")
    return result.stdout


def _probe(path: Path) -> tuple[int, int]:
    probe = _run(
        [
            _program("ffprobe"),
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels",
            "-of",
            "json",
            str(path),
        ]
    )
    try:
        stream = json.loads(probe)["streams"][0]
        rate, channels = int(stream["sample_rate"]), int(stream["channels"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise UnhertzError("Input has no readable audio stream.") from exc
    if channels not in (1, 2):
        raise UnhertzError(f"Input has {channels} channels. Convert it to mono or stereo first.")
    if rate <= 0:
        raise UnhertzError("Audio stream has an invalid sample rate.")
    return rate, channels


def _decode_pcm(path: Path, pcm: Path) -> None:
    _run(
        [
            _program("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "explode",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-c:a",
            "pcm_f32le",
            "-f",
            "f32le",
            str(pcm),
        ]
    )


def read_audio(path: Path) -> Audio:
    """Decode the first audio stream without normalizing or changing its rate."""
    path = Path(path).resolve()
    if not path.is_file():
        raise UnhertzError(f"Input file does not exist: {path}")
    if path.suffix.lower() not in {".wav", ".flac", ".mp3"}:
        raise UnhertzError("Supported input formats are WAV, FLAC and MP3.")
    rate, channels = _probe(path)
    with tempfile.TemporaryDirectory(prefix="unhertz-decode-") as directory:
        pcm = Path(directory) / "audio.f32"
        _decode_pcm(path, pcm)
        try:
            samples = np.fromfile(pcm, dtype="<f4")
        except MemoryError as exc:
            raise UnhertzError(
                "Not enough RAM to decode this track. "
                "Close other applications or use a shorter file."
            ) from exc
    if samples.size % channels:
        raise UnhertzError("Decoder returned an incomplete PCM frame.")
    return Audio(samples.reshape(-1, channels).T, rate)


def resample(audio: Audio, sample_rate: int) -> Audio:
    """Resample with FFmpeg's high-quality sinc resampler, preserving gain."""
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise UnhertzError("Target sample rate must be a positive integer.")
    if sample_rate == audio.sample_rate:
        return audio
    with tempfile.TemporaryDirectory(prefix="unhertz-resample-") as directory:
        pcm = Path(directory) / "audio.f32"
        _run(
            [
                _program("ffmpeg"),
                "-nostdin",
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(audio.sample_rate),
                "-ac",
                str(audio.samples.shape[0]),
                "-i",
                "pipe:0",
                "-af",
                "aresample=filter_size=64:phase_shift=10",
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",
                str(pcm),
            ],
            audio.samples.T.astype("<f4", copy=False).tobytes(),
        )
        samples = np.fromfile(pcm, dtype="<f4")
    return Audio(samples.reshape(-1, audio.samples.shape[0]).T, sample_rate)


def _validate_output(path: Path, original: Audio) -> None:
    """Decode encoded bytes before publication, inspecting PCM in bounded chunks."""
    if not path.stat().st_size:
        raise UnhertzError("Encoder produced an empty file; output was not saved.")
    rate, channels = _probe(path)
    if rate != original.sample_rate or channels != original.samples.shape[0]:
        raise UnhertzError(
            "Encoded output changed the sample rate or channels; output was not saved."
        )
    with tempfile.TemporaryDirectory(prefix="unhertz-validate-") as directory:
        pcm = Path(directory) / "audio.f32"
        _decode_pcm(path, pcm)
        if pcm.stat().st_size != original.samples.size * 4:
            raise UnhertzError("Encoded output has the wrong duration; output was not saved.")
        with pcm.open("rb") as stream:
            while True:
                block = np.fromfile(stream, dtype="<f4", count=1024 * 1024)
                if not block.size:
                    break
                if not np.isfinite(block).all():
                    raise UnhertzError(
                        "Encoded output has non-finite samples; output was not saved."
                    )


def write_audio(audio: Audio, path: Path, format: str, force: bool = False) -> float:
    """Encode atomically; return the uniform gain applied to prevent PCM clipping.

    MP3 reserves 1 dB of sample-peak headroom for lossy reconstruction. This is
    not a true-peak guarantee. WAV/FLAC use 24-bit PCM. Samples are never clipped.
    """
    format = format.lower()
    codecs = {
        "wav": ["-c:a", "pcm_s24le", "-f", "wav"],
        "flac": ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", "-f", "flac"],
        "mp3": ["-c:a", "libmp3lame", "-b:a", "320k", "-f", "mp3"],
    }
    if format not in codecs:
        raise UnhertzError("Output format must be wav, flac or mp3.")
    if format == "mp3" and audio.sample_rate not in {
        8000,
        11025,
        12000,
        16000,
        22050,
        24000,
        32000,
        44100,
        48000,
    }:
        raise UnhertzError(
            f"MP3 cannot preserve the {audio.sample_rate} Hz sample rate. "
            "Use --format wav or --format flac, or resample the source to 44100 or 48000 Hz."
        )
    # Do not resolve the final component: replacing a symlink must never replace its target.
    path = Path(path).absolute()
    if os.path.lexists(path) and not force:
        raise UnhertzError(f"Output already exists: {path}. Use --force to replace it.")
    if not path.parent.is_dir():
        raise UnhertzError(f"Output directory does not exist: {path.parent}")
    if not np.isfinite(audio.samples).all():
        raise UnhertzError("Cannot export NaN or infinite samples.")
    peak = float(np.max(np.abs(audio.samples)))
    ceiling = 10 ** (-1 / 20) if format == "mp3" else 1 - 2**-23
    gain = min(1.0, ceiling / peak) if peak else 1.0
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".unhertz-", suffix=f".{format}", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
        _run(
            [
                _program("ffmpeg"),
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "f32le",
                "-ar",
                str(audio.sample_rate),
                "-ac",
                str(audio.samples.shape[0]),
                "-i",
                "pipe:0",
                "-map_metadata",
                "-1",
                *codecs[format],
                str(temporary),
            ],
            (audio.samples.T * gain).astype("<f4", copy=False).tobytes(),
        )
        _validate_output(temporary, audio)
        if force:
            os.replace(temporary, path)
        else:
            # Same-directory hard linking gives atomic no-clobber semantics, even under races.
            os.link(temporary, path)
    except FileExistsError as exc:
        raise UnhertzError(f"Output already exists: {path}. Use --force to replace it.") from exc
    except OSError as exc:
        raise UnhertzError(f"Could not write output {path}: {exc}") from exc
    except MemoryError as exc:
        raise UnhertzError(
            "Not enough RAM to export this track. Close other applications or use a shorter file."
        ) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return gain
