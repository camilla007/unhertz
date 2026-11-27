"""Public command behavior with deterministic PCM and mocked inference."""

import numpy as np
import pytest

from unhertz import audio, cli, separation
from unhertz.audio import Audio
from unhertz.exceptions import UnhertzError


@pytest.fixture
def processing(monkeypatch, tmp_path):
    source = tmp_path / "song.mp3"
    source.write_bytes(b"input bytes hashed by orchestration")
    original = Audio(np.full((2, 128), 0.8, dtype=np.float32), 44100)
    calls = []
    exports = []

    def separate(original, targets, **kwargs):
        calls.append((targets, kwargs))
        kwargs["report"]("Device: CPU; model test-double")
        return {name: Audio(np.full_like(original.samples, 0.1), 44100) for name in targets}

    def write(result, destination, output_format, force=False):
        exports.append((result, destination, output_format, force))
        destination.write_bytes(b"encoded by test double")
        return 1.0

    monkeypatch.setattr(audio, "read_audio", lambda path: original)
    monkeypatch.setattr(audio, "write_audio", write)
    monkeypatch.setattr(separation, "separate_targets", separate)
    return source, original, calls, exports


@pytest.mark.parametrize(
    ("operation", "requested", "expected", "suffix"),
    [
        ("--remove", "vox", 0.7, "unhertz"),
        ("--remove", "guitar,bass", 0.6, "unhertz"),
        ("--remove", "cymbals", 0.5, "unhertz"),
        ("--reduce", "cymbals:75", 0.575, "unhertz"),
        ("--reduce", "vocals:0", 0.8, "unhertz"),
        ("--isolate", "vox", 0.1, "vocals"),
        ("--isolate", "crash", 0.1, "crash"),
        ("--isolate", "vocals,bass", 0.2, "bass_vocals"),
    ],
)
def test_processing_operations(
    processing, capsys, tmp_path, operation, requested, expected, suffix
):
    source, original, calls, exports = processing
    result = cli.main([str(source), operation, requested, "--cache-dir", str(tmp_path / "cache")])
    assert result == 0
    assert len(exports) == 1
    rendered, path, output_format, force = exports[0]
    np.testing.assert_allclose(rendered.samples, expected, atol=1e-6)
    np.testing.assert_allclose(original.samples, 0.8)
    assert path == source.with_name(f"song_{suffix}.mp3")
    assert output_format == "mp3"
    assert force is False
    captured = capsys.readouterr()
    assert captured.out.strip() == str(path)
    assert "Saved in" in captured.err
    if requested == "vocals:0":
        assert calls == []
    if requested == "cymbals":
        assert calls[0][0] == ("hihat", "ride", "crash")


@pytest.mark.parametrize(
    "value",
    [
        "vocals:-1",
        "vocals:101",
        "bass:nan",
        "bass:inf",
        "bass:no",
        "cymbals",
        "vocals:",
        "vox:10,vocals:20",
        "cymbals:20,hh:30",
    ],
)
def test_invalid_reduction_fails_before_inference(processing, capsys, value):
    source, _, calls, exports = processing
    assert cli.main([str(source), "--reduce", value]) == 1
    assert not calls and not exports
    assert "unhertz:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        ["--remove", "vocals", "--isolate", "drums"],
        ["--reduce", "vocals:20", "--remove", "bass"],
        ["--remove", "vocals", "--quiet", "--verbose"],
    ],
)
def test_incompatible_options_rejected(options):
    with pytest.raises(SystemExit) as error:
        cli.main(["song.mp3", *options])
    assert error.value.code == 2


def test_quiet_and_explicit_output(processing, capsys, tmp_path):
    source, _, _, exports = processing
    output = tmp_path / "result.wav"
    assert cli.main([str(source), "--remove", "vocals", "--output", str(output), "--quiet"]) == 0
    assert exports[0][1:3] == (output, "wav")
    captured = capsys.readouterr()
    assert captured.out == f"{output}\n"
    assert captured.err == ""


def test_format_and_extension_conflict(processing, capsys, tmp_path):
    source, _, calls, exports = processing
    assert (
        cli.main(
            [
                str(source),
                "--remove",
                "bass",
                "--output",
                str(tmp_path / "a.wav"),
                "--format",
                "flac",
            ]
        )
        == 1
    )
    assert not calls and not exports
    assert "conflicts" in capsys.readouterr().err


def test_format_default_name(processing):
    source, _, _, exports = processing
    assert cli.main([str(source), "--isolate", "vocals", "--format", "flac"]) == 0
    assert exports[0][1:] == (source.with_name("song_vocals.flac"), "flac", False)


def test_overwrite_requires_force_and_never_replaces_source(processing, capsys):
    source, _, calls, exports = processing
    output = source.with_name("song_unhertz.mp3")
    output.write_bytes(b"previous output")
    base = [str(source), "--remove", "bass"]
    assert cli.main(base) == 1
    assert not calls and not exports
    assert output.read_bytes() == b"previous output"
    assert "--force" in capsys.readouterr().err
    assert cli.main([*base, "--force"]) == 0
    assert exports[0][3] is True
    assert cli.main([*base, "--output", str(source), "--force"]) == 1
    assert source.read_bytes() == b"input bytes hashed by orchestration"


def test_capability_failure_and_list_mode(processing, capsys):
    source, _, calls, exports = processing
    assert cli.main([str(source), "--remove", "guitar", "--model", "htdemucs"]) == 1
    assert "cannot separate" in capsys.readouterr().err
    assert not calls and not exports
    assert cli.main(["--list-instruments"]) == 0
    assert "cymbals=hihat,ride,crash" in capsys.readouterr().out
    assert cli.main([str(source), "--list-instruments", "--remove", "bass"]) == 1


def test_inference_failure_is_actionable_and_does_not_export(processing, monkeypatch, capsys):
    source, _, _, exports = processing

    def fail(*args, **kwargs):
        raise UnhertzError("CUDA unavailable; use --device cpu.")

    monkeypatch.setattr(separation, "separate_targets", fail)
    assert cli.main([str(source), "--remove", "vocals", "--quiet"]) == 1
    assert not exports
    captured = capsys.readouterr()
    assert "--device cpu" in captured.err
    assert captured.out == ""
    assert "Traceback" not in captured.err


def test_model_download_requires_licence_acknowledgement(capsys):
    assert cli.main(["models", "download", "htdemucs"]) == 1
    assert "--acknowledge-unclear-license" in capsys.readouterr().err


def test_help_and_models_do_not_import_torch(tmp_path):
    import subprocess
    import sys

    script = (
        "import sys; from unhertz.cli import main; "
        "main(['models']); assert 'torch' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "weights: Unknown" in result.stdout
    result = subprocess.run(
        [sys.executable, "-m", "unhertz", "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "--remove" in result.stdout


def test_missing_local_input_reports_clear_error(capsys):
    assert cli.main(["https://example.com/song.mp3", "--remove", "vocals"]) == 1
    assert "existing local" in capsys.readouterr().err


def test_symlink_output_rejected_even_with_force(processing, tmp_path, capsys):
    source, _, calls, exports = processing
    target = tmp_path / "other.mp3"
    target.write_bytes(b"preserve")
    link = tmp_path / "link.mp3"
    link.symlink_to(target)
    assert cli.main([str(source), "--remove", "bass", "--output", str(link), "--force"]) == 1
    assert not calls and not exports
    assert "symlink" in capsys.readouterr().err
    assert target.read_bytes() == b"preserve"
