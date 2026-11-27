from pathlib import Path

import numpy as np
import pytest

from unhertz import backends, separation
from unhertz.audio import Audio
from unhertz.cache import Cache
from unhertz.exceptions import UnhertzError


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model"
    checkpoint.write_bytes(b"fixture weights")
    monkeypatch.setattr(separation, "checkpoint_paths", lambda *args: (checkpoint, None))
    monkeypatch.setattr(separation, "resolve_device", lambda *args: "cpu")
    monkeypatch.setattr(separation, "_runtime", lambda: {"fixture": "1"})
    calls = []

    def infer(audio, spec, *args):
        calls.append((spec.name, audio.samples.shape))
        return {stem: Audio(audio.samples * 0.2, audio.sample_rate) for stem in spec.stems}

    monkeypatch.setattr(backends, "separate", infer)
    return Cache(tmp_path / "cache"), calls, checkpoint


def test_only_required_stages_and_reuses_all_stems(pipeline):
    cache, calls, _ = pipeline
    audio = Audio(np.ones((2, 1000), dtype=np.float32) * 0.1, 44100)
    options = {"cache": cache, "input_hash": "fixture"}
    separation.separate_targets(audio, ("vocals",), **options)
    assert [name for name, _ in calls] == ["htdemucs"]
    stems = separation.separate_targets(audio, ("hihat", "ride", "crash"), **options)
    assert [name for name, _ in calls] == ["htdemucs", "drumsep-6stem"]
    assert set(stems) == {"hihat", "ride", "crash"}
    separation.separate_targets(audio, ("kick",), **options)
    assert len(calls) == 2


def test_mono_model_input_stereo_and_guitar_model_selection(pipeline):
    cache, calls, _ = pipeline
    audio = Audio(np.ones((1, 1000), dtype=np.float32), 44100)
    separation.separate_targets(audio, ("guitar",), cache=cache, input_hash="fixture")
    assert calls == [("htdemucs_6s", (2, 1000))]


def test_changed_checkpoint_and_pcm_invalidate_cache(pipeline):
    cache, calls, checkpoint = pipeline
    audio = Audio(np.ones((2, 1000), dtype=np.float32), 44100)
    options = {"cache": cache, "input_hash": "fixture"}
    separation.separate_targets(audio, ("vocals",), **options)
    checkpoint.write_bytes(b"different weights")
    separation.separate_targets(audio, ("vocals",), **options)
    separation.separate_targets(Audio(audio.samples * 0.5, 44100), ("vocals",), **options)
    assert len(calls) == 3


def test_no_cache_repeats_inference(pipeline):
    cache, calls, _ = pipeline
    audio = Audio(np.ones((2, 1000), dtype=np.float32), 44100)
    for _ in range(2):
        separation.separate_targets(
            audio, ("vocals",), cache=cache, input_hash="fixture", use_cache=False
        )
    assert len(calls) == 2
    assert cache.info()["separations"] == 0


def test_wrong_backend_output_does_not_populate_cache(pipeline, monkeypatch):
    cache, _, _ = pipeline
    audio = Audio(np.ones((2, 1000), dtype=np.float32), 44100)
    monkeypatch.setattr(backends, "separate", lambda *args: {"vocals": audio})
    with pytest.raises(UnhertzError, match="unexpected stem"):
        separation.separate_targets(audio, ("vocals",), cache=cache, input_hash="fixture")
    assert cache.info()["separations"] == 0


def test_custom_drum_checkpoint_requires_config(tmp_path):
    from unhertz.models import get_model

    weights = tmp_path / "weights.ckpt"
    weights.touch()
    with pytest.raises(UnhertzError, match="--drum-config"):
        separation.checkpoint_paths(Cache(tmp_path), get_model("drumsep-6stem"), weights)


def test_config_without_checkpoint_rejected(tmp_path):
    from unhertz.models import get_model

    with pytest.raises(UnhertzError, match="--drum-checkpoint"):
        separation.checkpoint_paths(
            Cache(tmp_path), get_model("drumsep-6stem"), None, Path("config.yaml")
        )
