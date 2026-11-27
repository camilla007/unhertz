"""Remix estimated targets against the original mixture, retaining residuals."""

from __future__ import annotations

import math

import numpy as np

from unhertz.audio import Audio, resample
from unhertz.exceptions import UnhertzError


def _align(stem: Audio, original: Audio) -> np.ndarray:
    samples = resample(stem, original.sample_rate).samples
    channels, frames = original.samples.shape
    if samples.shape[0] != channels:
        if channels == 1 and samples.shape[0] == 2:
            samples = samples.mean(axis=0, keepdims=True)
        else:
            raise UnhertzError("Stem channels do not match the original audio.")
    difference = frames - samples.shape[1]
    if abs(difference) > 2:
        raise UnhertzError(
            f"Stem alignment failed: expected {frames} frames, received {samples.shape[1]}."
        )
    if difference > 0:
        samples = np.pad(samples, ((0, 0), (0, difference)))
    return samples[:, :frames]


def remix(
    original: Audio,
    stems: dict[str, Audio],
    reductions: dict[str, float] | None = None,
    isolate: tuple[str, ...] | None = None,
) -> Audio:
    """Subtract reduction percentages, or sum isolated stems, without normalization.

    Adapters must return gain-correct, latency-compensated estimates. Length
    validation cannot detect a phase shift; no blind correlation is performed.
    """
    if reductions is not None and isolate is not None:
        raise UnhertzError("Isolation and reduction cannot be combined.")
    if not reductions and not isolate:
        raise UnhertzError("Select at least one instrument to reduce or isolate.")
    selected = tuple(reductions) if reductions is not None else isolate
    if len(set(selected)) != len(selected):
        raise UnhertzError("An instrument may only be selected once.")
    missing = set(selected) - stems.keys()
    if missing:
        raise UnhertzError(
            f"The model did not return requested stems: {', '.join(sorted(missing))}."
        )
    result = np.zeros_like(original.samples) if isolate is not None else original.samples.copy()
    for name in selected:
        amount = 100.0 if isolate is not None else reductions[name]
        if not math.isfinite(amount) or not 0 <= amount <= 100:
            raise UnhertzError("Reduction percentages must be finite numbers from 0 to 100.")
        aligned = _align(stems[name], original)
        if isolate is not None:
            result += aligned
        elif amount:
            result -= aligned * (amount / 100.0)
    return Audio(result, original.sample_rate)
