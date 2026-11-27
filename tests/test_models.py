"""Capability boundaries and backend failures, without downloading models."""

import importlib
import sys
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from unhertz import backends
from unhertz.audio import Audio
from unhertz.exceptions import UnhertzError
from unhertz.models import MODELS, get_model, requires_drumsep, resolve_targets, select_model


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ("cymbals", ("hihat", "ride", "crash")),
        ("hh,vox,guitars", ("hihat", "vocals", "guitar")),
        (" Guitars , BASS ", ("guitar", "bass")),
    ],
)
def test_aliases(selection, expected):
    assert resolve_targets(selection) == expected


@pytest.mark.parametrize(
    "selection", ["", "vocals,", "tuba", "vox,vocals", "cymbals,hh", "drums,kick", "hh,hihat"]
)
def test_bad_or_overlapping_targets(selection):
    with pytest.raises(UnhertzError):
        resolve_targets(selection)


def test_capability_routing():
    assert select_model(resolve_targets("vocals,bass")).name == "htdemucs"
    assert select_model(resolve_targets("guitar,bass")).name == "htdemucs_6s"
    assert select_model(resolve_targets("cymbals")).name == "htdemucs"
    assert requires_drumsep(resolve_targets("cymbals"))
    assert not requires_drumsep(resolve_targets("drums"))
    with pytest.raises(UnhertzError, match="cannot separate"):
        select_model(("guitar",), "htdemucs")
    with pytest.raises(UnhertzError, match="isolated drum track"):
        select_model(("kick",), "drumsep-6stem")
    with pytest.raises(UnhertzError, match="Unknown model"):
        get_model("imaginary")


def test_registry_records_weight_uncertainty_and_full_digests():
    for spec in MODELS.values():
        assert spec.code_license == "MIT"
        assert spec.checkpoint_license.startswith("Unknown")
        assert len(spec.checkpoint_sha256) == 64
        assert spec.checkpoint_url.startswith("https://")


def test_registry_import_does_not_load_ml(monkeypatch):
    import unhertz.models as models

    before = set(sys.modules)
    importlib.reload(models)
    assert not ({"torch", "demucs", "mdxnet_infer"} & (set(sys.modules) - before))


def test_device_selection(monkeypatch):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert backends.resolve_device("auto") == "cpu"
    assert backends.resolve_device("cpu") == "cpu"
    with pytest.raises(UnhertzError, match="CUDA is unavailable"):
        backends.resolve_device("cuda")
    torch.cuda.is_available = lambda: True
    assert backends.resolve_device("auto") == "cuda"
    assert backends.resolve_device("cpu") == "cpu"


def test_safe_metadata_decoder():
    assert backends._decode_metadata(
        {"segment": {"_type": "fraction", "numerator": 39, "denominator": 5}}
    ) == {"segment": Fraction(39, 5)}
    with pytest.raises(UnhertzError, match="Unsupported type"):
        backends._decode_metadata({"_type": "python_class", "name": "os.system"})


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_metadata_rejects_nonfinite_nested_numbers(number):
    with pytest.raises(UnhertzError, match="finite numbers"):
        backends._decode_metadata({"args": [1, {"segment": number}]})


def test_mdx_config_supports_official_inert_tuple_without_global_loader_changes(tmp_path):
    import yaml

    path = tmp_path / "drumsep.yaml"
    path.write_text(
        "audio:\n  sample_rate: 44100\n  num_channels: 2\n"
        "training:\n  instruments: [kick, snare, toms, hh, ride, crash]\n"
        "augmentations:\n  mixup_probs: !!python/tuple [0.2, 0.02]\n",
        encoding="utf-8",
    )
    data = backends._load_mdx_config(path)
    assert data["augmentations"]["mixup_probs"] == (0.2, 0.02)
    assert data["audio"] == {"sample_rate": 44100, "num_channels": 2}
    assert data["training"]["instruments"] == ["kick", "snare", "toms", "hh", "ride", "crash"]
    with pytest.raises(yaml.constructor.ConstructorError):
        yaml.safe_load("!!python/tuple [0.2, 0.02]")


@pytest.mark.parametrize(
    "document",
    [
        "!!python/object/apply:builtins.str ['unsafe']",
        "!!python/object:builtins.object {}",
        "!!python/name:os.system ''",
        "augmentations: !!python/tuple [!!python/object/apply:builtins.str ['unsafe']]",
    ],
)
def test_mdx_config_rejects_python_object_tags(tmp_path, document):
    import yaml

    path = tmp_path / "unsafe.yaml"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        backends._load_mdx_config(path)


def test_backend_shape_and_failure_checks(monkeypatch, tmp_path):
    audio = Audio(np.zeros((2, 32), dtype=np.float32), 44100)
    spec = get_model("htdemucs")
    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.touch()
    monkeypatch.setattr(backends, "_demucs", lambda *args: {"vocals": audio})
    with pytest.raises(UnhertzError, match="unexpected stem names"):
        backends.separate(audio, spec, checkpoint)
    monkeypatch.setattr(
        backends,
        "_demucs",
        lambda *args: {
            name: Audio(np.zeros((2, 31), dtype=np.float32), 44100) for name in spec.stems
        },
    )
    with pytest.raises(UnhertzError, match="misaligned"):
        backends.separate(audio, spec, checkpoint)

    def oom(*args):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(backends, "_demucs", oom)
    with pytest.raises(UnhertzError, match="--device cpu"):
        backends.separate(audio, spec, checkpoint, device="cuda")
    with pytest.raises(UnhertzError, match="requires stereo"):
        backends.separate(Audio(np.zeros((1, 32)), 44100), spec, checkpoint)
    with pytest.raises(UnhertzError, match="Checkpoint is missing"):
        backends.separate(audio, spec, tmp_path / "missing")


def test_backend_returns_aligned_audio(monkeypatch, tmp_path):
    audio = Audio(np.ones((2, 32), dtype=np.float32), 44100)
    spec = get_model("htdemucs")
    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.touch()
    expected = {name: audio for name in spec.stems}
    monkeypatch.setattr(backends, "_demucs", lambda *args: expected)
    assert backends.separate(audio, spec, checkpoint) == expected


def test_demucs_rejects_arbitrary_metadata_classes(monkeypatch, tmp_path):
    class Handle:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def metadata(self):
            return {"klass": "os.system", "args": '["touch bad"]', "kwargs": "{}"}

    monkeypatch.setitem(sys.modules, "demucs", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "demucs.htdemucs", SimpleNamespace(HTDemucs=object))
    monkeypatch.setitem(
        sys.modules, "safetensors", SimpleNamespace(safe_open=lambda *a, **k: Handle())
    )
    with pytest.raises(UnhertzError, match="non-quantized HTDemucs"):
        backends._load_demucs(tmp_path / "weights.safetensors", get_model("htdemucs"))


def test_mdx_loads_data_only_without_upstream_downloader(monkeypatch, tmp_path):
    spec = get_model("drumsep-6stem")
    audio = Audio(np.zeros((2, 32)), 44100)
    loaded = []
    state = {"weight": np.ones((2, 2))}
    config = SimpleNamespace(
        training=SimpleNamespace(
            instruments=["kick", "snare", "toms", "hh", "ride", "crash"],
            target_instrument=None,
        ),
        audio=SimpleNamespace(sample_rate=44100, num_channels=2),
    )

    def load(path, **kwargs):
        loaded.append((path, kwargs))
        return {"state_dict": state}

    class Engine:
        def __init__(self, **kwargs):
            assert kwargs["model_path"] is None
            self.model = SimpleNamespace(load_state_dict=self.load_state)

        def load_state(self, value, strict):
            assert value is state
            assert strict

        def separate(self, samples, sample_rate, progress, batch_size):
            assert sample_rate == 44100
            assert progress is False
            assert batch_size == 1
            return {name: samples.copy() for name in config.training.instruments}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=load, Tensor=np.ndarray))
    monkeypatch.setitem(sys.modules, "yaml", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mdxnet_infer", SimpleNamespace(MDX23CInference=Engine))
    monkeypatch.setitem(
        sys.modules,
        "mdxnet_infer.config",
        SimpleNamespace(MDX23CConfig=SimpleNamespace(drumsep_6stem=lambda: config)),
    )
    checkpoint = tmp_path / "weights.ckpt"
    stems = backends._mdxnet(audio, spec, checkpoint, None, "cpu")
    assert loaded == [(checkpoint, {"map_location": "cpu", "weights_only": True})]
    assert tuple(stems) == spec.stems
    assert "hihat" in stems and "hh" not in stems
