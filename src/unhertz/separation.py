"""Capability-driven orchestration; decoding, inference, and remix stay separate."""

from __future__ import annotations

import gc
import hashlib
import platform
import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from threading import Event, Thread

from unhertz import __version__
from unhertz.audio import Audio, resample
from unhertz.cache import Cache, file_hash
from unhertz.exceptions import UnhertzError
from unhertz.models import ModelSpec, get_model, requires_drumsep, select_model


def resolve_device(requested: str, report: Callable[[str], None]) -> str:
    from unhertz.backends import resolve_device as backend_device

    device = backend_device(requested)
    if requested == "auto" and device == "cpu":
        report("CUDA unavailable. Using CPU; processing may take longer.")
    if device == "cuda":
        import torch

        report(f"Device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        report("Device: CPU")
    return device


def checkpoint_paths(
    cache: Cache, spec: ModelSpec, checkpoint: Path | None, config: Path | None = None
) -> tuple[Path, Path | None]:
    if config is not None and checkpoint is None:
        raise UnhertzError("A custom drum configuration requires --drum-checkpoint.")
    if checkpoint is not None:
        if not checkpoint.is_file():
            raise UnhertzError(f"Checkpoint does not exist: {checkpoint}")
        if spec.backend == "mdxnet" and config is None:
            raise UnhertzError("A supplied DrumSep checkpoint requires --drum-config.")
    else:
        checkpoint = cache.checkpoint(spec.checkpoint_url, spec.checkpoint_sha256)
        if spec.config_url and spec.config_sha256:
            config = cache.checkpoint(spec.config_url, spec.config_sha256)
    if config is not None and not config.is_file():
        raise UnhertzError(f"Model configuration does not exist: {config}")
    return checkpoint, config


def _runtime() -> dict:
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "demucs", "mdxnet-infer", "numpy", "librosa", "julius"):
        try:
            result[name] = version(name)
            provenance = distribution(name).read_text("direct_url.json")
            if provenance:
                result[name + "_source"] = provenance
        except PackageNotFoundError:
            result[name] = None
    import torch

    result["cuda"] = torch.version.cuda
    result["cudnn"] = torch.backends.cudnn.version()
    result["matmul_precision"] = torch.get_float32_matmul_precision()
    result["cudnn_deterministic"] = torch.backends.cudnn.deterministic
    result["cudnn_benchmark"] = torch.backends.cudnn.benchmark
    return result


def separate_targets(
    audio: Audio,
    targets: tuple[str, ...],
    *,
    cache: Cache,
    input_hash: str,
    model: str = "auto",
    device: str = "auto",
    checkpoint: Path | None = None,
    drum_checkpoint: Path | None = None,
    drum_config: Path | None = None,
    use_cache: bool = True,
    report: Callable[[str], None] = lambda message: None,
) -> dict[str, Audio]:
    full = select_model(targets, model)
    drum = get_model("drumsep-6stem") if requires_drumsep(targets) else None
    digests = []
    for spec, local in ((full, checkpoint), (drum, drum_checkpoint)):
        if spec is not None and local is None:
            digests.append(spec.checkpoint_sha256)
            if spec.config_sha256:
                digests.append(spec.config_sha256)
    with cache.hold_models(digests):
        full_paths = checkpoint_paths(cache, full, checkpoint)
        drum_paths = checkpoint_paths(cache, drum, drum_checkpoint, drum_config) if drum else None
        selected_device = resolve_device(device, report)
        runtime = _runtime()

        def stage(source: Audio, spec: ModelSpec, paths: tuple[Path, Path | None]) -> dict:
            import numpy as np

            from unhertz.backends import separate

            model_audio = resample(source, spec.sample_rate)
            if model_audio.samples.shape[0] == 1:
                model_audio = Audio(
                    np.repeat(model_audio.samples, 2, axis=0), model_audio.sample_rate
                )
            pcm_hash = hashlib.sha256(
                memoryview(np.ascontiguousarray(model_audio.samples))
            ).hexdigest()
            metadata = {
                "unhertz": __version__,
                "adapter_revision": 1,
                "input": input_hash,
                "pcm": pcm_hash,
                "shape": list(model_audio.samples.shape),
                "sample_rate": model_audio.sample_rate,
                "model": spec.name,
                "checkpoint": file_hash(paths[0]),
                "config": file_hash(paths[1]) if paths[1] else None,
                "device": selected_device,
                "runtime": runtime,
                "seed": 0,
                "inference": "upstream-overlap-float32-shifts1-batch1",
            }
            report(f"Separating with {spec.name} on {selected_device}...")

            def validate(result: dict) -> None:
                if set(result) != set(spec.stems):
                    raise UnhertzError(f"Model {spec.name} returned unexpected stem names.")
                for name, stem in result.items():
                    if stem.sample_rate != spec.sample_rate:
                        raise UnhertzError(f"Model {spec.name} returned an invalid sample rate.")
                    if stem.samples.shape != model_audio.samples.shape:
                        raise UnhertzError(f"Model stem {name} is not aligned to its input.")

            def compute() -> dict:
                finished = Event()
                started = time.monotonic()

                def heartbeat() -> None:
                    while not finished.wait(30):
                        report(
                            f"{spec.name}: still processing ({time.monotonic() - started:.0f}s)."
                        )

                progress = Thread(target=heartbeat, daemon=True)
                progress.start()
                try:
                    result = separate(model_audio, spec, paths[0], paths[1], selected_device)
                    validate(result)
                    return result
                finally:
                    finished.set()
                    progress.join()
                    gc.collect()

            if use_cache:
                result, hit = cache.separation(metadata, compute, validate)
                if hit:
                    report(f"Reused verified {spec.name} separation cache.")
                return result
            return compute()

        stems = stage(audio, full, full_paths)
        if drum and drum_paths:
            components = stage(stems["drums"], drum, drum_paths)
            stems.update(components)
        return {name: stems[name] for name in targets}
