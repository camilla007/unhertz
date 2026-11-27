import numpy as np
import pytest

from unhertz.audio import Audio
from unhertz.exceptions import UnhertzError
from unhertz.remix import remix


def audio(value, frames=8):
    return Audio(np.full((2, frames), value, dtype=np.float32), 44100)


def test_subtraction_preserves_separator_residual():
    original = audio(0.8)
    result = remix(original, {"drums": audio(0.3), "bass": audio(0.2)}, {"drums": 100})
    np.testing.assert_allclose(result.samples, 0.5)
    np.testing.assert_allclose(original.samples, 0.8)


def test_multiple_targets_and_percentage_semantics():
    result = remix(
        audio(0.8), {"ride": audio(0.2), "crash": audio(0.4)}, {"ride": 100, "crash": 75}
    )
    np.testing.assert_allclose(result.samples, 0.3, atol=1e-7)


@pytest.mark.parametrize("percentage,expected", [(0, 0.8), (25, 0.7), (75, 0.5), (100, 0.4)])
def test_reduction_endpoints(percentage, expected):
    result = remix(audio(0.8), {"vocals": audio(0.4)}, {"vocals": percentage})
    np.testing.assert_allclose(result.samples, expected)


def test_multiple_isolated_stems():
    result = remix(audio(0.8), {"ride": audio(0.2), "crash": audio(0.4)}, isolate=("ride", "crash"))
    np.testing.assert_allclose(result.samples, 0.6)


@pytest.mark.parametrize("value", [-1, 101, float("nan"), float("inf")])
def test_invalid_reduction(value):
    with pytest.raises(UnhertzError, match="percentages"):
        remix(audio(0.8), {"drums": audio(0.2)}, {"drums": value})


def test_misaligned_stem_rejected():
    with pytest.raises(UnhertzError, match="alignment"):
        remix(audio(0.8), {"drums": audio(0.2, frames=4)}, {"drums": 100})


def test_rounding_padding_only():
    result = remix(audio(0.8), {"drums": audio(0.2, frames=7)}, {"drums": 100})
    np.testing.assert_allclose(result.samples[:, :7], 0.6)
    np.testing.assert_allclose(result.samples[:, 7:], 0.8)


def test_incompatible_channels_rejected():
    with pytest.raises(UnhertzError, match="channels"):
        remix(audio(0.8), {"drums": Audio(np.zeros((1, 8)), 44100)}, {"drums": 100})


def test_stereo_estimate_downmixed_for_mono_input():
    original = Audio(np.full((1, 8), 0.8), 44100)
    result = remix(original, {"drums": audio(0.2)}, {"drums": 100})
    assert result.samples.shape == (1, 8)
    np.testing.assert_allclose(result.samples, 0.6)


def test_missing_stem_and_ambiguous_operation():
    with pytest.raises(UnhertzError, match="requested stems"):
        remix(audio(0.8), {}, {"drums": 100})
    with pytest.raises(UnhertzError, match="cannot be combined"):
        remix(audio(0.8), {"drums": audio(0.2)}, {"drums": 100}, ("drums",))
