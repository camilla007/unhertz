"""Opt-in real-model tests. Never download a model or audio fixture implicitly."""

import os
from pathlib import Path

import numpy as np
import pytest

from unhertz.audio import read_audio
from unhertz.cache import Cache, file_hash
from unhertz.cli import main
from unhertz.separation import separate_targets

pytestmark = pytest.mark.integration


def settings():
    source = os.environ.get("UNHERTZ_TEST_AUDIO")
    cache = os.environ.get("UNHERTZ_TEST_CACHE")
    if not source or not cache:
        pytest.skip("Set UNHERTZ_TEST_AUDIO and UNHERTZ_TEST_CACHE to prepared local assets")
    return Path(source), Path(cache), os.environ.get("UNHERTZ_TEST_DEVICE", "cpu")


@pytest.mark.parametrize("target", ["vocals", "guitar", "cymbals"])
def test_real_remove_isolate_reduce(tmp_path, target):
    source, cache_root, device = settings()
    if target == "cymbals" and os.environ.get("UNHERTZ_TEST_DRUMSEP") != "1":
        pytest.skip("Set UNHERTZ_TEST_DRUMSEP=1 with prepared DrumSep weights/dependency")
    if target == "guitar" and os.environ.get("UNHERTZ_TEST_SIX_SOURCE") != "1":
        pytest.skip("Set UNHERTZ_TEST_SIX_SOURCE=1 with prepared six-source weights")
    from unhertz.models import resolve_targets

    original = read_audio(source)
    stems = separate_targets(
        original,
        resolve_targets(target),
        cache=Cache(cache_root),
        input_hash=file_hash(source),
        device=device,
    )
    from unhertz.remix import remix

    reference = remix(original, stems, isolate=resolve_targets(target))
    assert np.max(np.abs(reference.samples)) > 1e-7, "Model unexpectedly returned silent estimates"
    common = [str(source), "--device", device, "--cache-dir", str(cache_root), "--quiet"]
    for operation, argument, coefficient in (
        ("--remove", target, 1.0),
        ("--reduce", f"{target}:75", 0.75),
        ("--isolate", target, None),
    ):
        output = tmp_path / f"{target}-{operation[2:]}.wav"
        assert main([*common, operation, argument, "--output", str(output)]) == 0
        actual = read_audio(output)
        assert actual.sample_rate == original.sample_rate
        assert actual.samples.shape == original.samples.shape
        expected = (
            reference.samples
            if coefficient is None
            else (original.samples - coefficient * reference.samples)
        )
        peak = float(np.max(np.abs(expected)))
        gain = min(1.0, (1 - 2**-23) / peak) if peak else 1.0
        np.testing.assert_allclose(actual.samples, expected * gain, atol=4e-7, rtol=1e-5)
        assert not np.array_equal(actual.samples, original.samples)
