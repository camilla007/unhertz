"""Lazy, in-process model inference. Audio I/O and downloads belong to the caller."""

import json
import math
import random
from fractions import Fraction
from pathlib import Path
from threading import Lock

from .audio import Audio
from .exceptions import UnhertzError
from .models import ModelSpec

_RNG_LOCK = Lock()
INFERENCE_VERSION = "1"


def resolve_device(requested: str) -> str:
    """Only auto selection may fall back; explicit CUDA requests must be honored."""
    if requested not in {"auto", "cpu", "cuda"}:
        raise UnhertzError("Device must be auto, cpu, or cuda.")
    try:
        import torch
    except ImportError as exc:
        raise UnhertzError(
            "PyTorch is missing. Install 'unhertz[inference]' to run separation."
        ) from exc
    available = requested != "cpu" and torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise UnhertzError(
            "CUDA is unavailable. Check your PyTorch build/driver or use --device cpu."
        )
    return "cuda" if available and requested != "cpu" else "cpu"


def _decode_metadata(value):
    """Decode JSON init values, permitting only the known Fraction marker."""
    if isinstance(value, dict):
        if "_type" in value:
            if value["_type"] != "fraction":
                raise UnhertzError("Unsupported type in model metadata.")
            return Fraction(value["numerator"], value["denominator"])
        return {key: _decode_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_metadata(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise UnhertzError("Model metadata must contain only finite numbers.")
    return value


def _load_demucs(checkpoint: Path, spec: ModelSpec):
    from demucs.htdemucs import HTDemucs
    from safetensors import safe_open

    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("klass") != "demucs.htdemucs.HTDemucs" or "structure" in metadata:
            raise UnhertzError("Expected a non-quantized HTDemucs safetensors checkpoint.")
        args = _decode_metadata(json.loads(metadata["args"]))
        kwargs = _decode_metadata(json.loads(metadata["kwargs"]))
        model = HTDemucs(*args, **kwargs)
        if (
            tuple(model.sources) != spec.stems
            or model.samplerate != spec.sample_rate
            or model.audio_channels != 2
        ):
            raise UnhertzError(
                "Checkpoint stem/channel/sample-rate metadata does not match the model."
            )
        keys = handle.keys()  # safe_open is not a dict and exposes no iterator.
        model.load_state_dict({key: handle.get_tensor(key) for key in keys}, strict=True)
    return model.eval()


def _demucs(audio: Audio, spec: ModelSpec, checkpoint: Path, device: str) -> dict[str, Audio]:
    import numpy as np
    import torch
    from demucs.apply import apply_model

    model = _load_demucs(checkpoint, spec)
    mixture = torch.from_numpy(np.array(audio.samples, dtype=np.float32, copy=True))
    reference = mixture.mean(dim=0)
    mean = reference.mean()
    std = reference.std()
    # Mono cancellation in hard-panned, opposite-polarity stereo must not divide by zero.
    if not torch.isfinite(std) or std < 1e-8:
        std = mixture.std().clamp_min(1e-8)
    normalized = (mixture - mean) / std
    # apply_model uses Python's RNG for shift selection. Restore caller state and
    # serialize this small process-wide critical section for repeatable cache entries.
    with _RNG_LOCK:
        state = random.getstate()
        random.seed(0)
        try:
            with torch.inference_mode():
                estimates = apply_model(
                    model,
                    normalized[None],
                    shifts=1,
                    split=True,
                    overlap=0.25,
                    progress=False,
                    device=device,
                    num_workers=0,
                )[0]
        finally:
            random.setstate(state)
    estimates = (estimates * std + mean).cpu().numpy()
    return {
        stem: Audio(estimates[index], spec.sample_rate) for index, stem in enumerate(spec.stems)
    }


def _load_mdx_config(path: Path) -> dict:
    """Read data-only YAML, including the original checkpoint's inert tuple tag."""
    import yaml

    class ConfigLoader(yaml.SafeLoader):
        pass

    def construct_tuple(loader, node):
        return tuple(loader.construct_sequence(node, deep=True))

    ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", construct_tuple)
    with path.open(encoding="utf-8") as handle:
        return yaml.load(handle, Loader=ConfigLoader)


def _mdxnet(
    audio: Audio, spec: ModelSpec, checkpoint: Path, config_path: Path | None, device: str
) -> dict[str, Audio]:
    import torch
    from mdxnet_infer import MDX23CInference
    from mdxnet_infer.config import MDX23CConfig

    if config_path is None:
        config = MDX23CConfig.drumsep_6stem()
    else:
        config = MDX23CConfig.from_mapping(_load_mdx_config(config_path))
    names = tuple("hihat" if name == "hh" else name for name in config.training.instruments)
    if (
        names != spec.stems
        or config.training.target_instrument is not None
        or config.audio.sample_rate != spec.sample_rate
        or config.audio.num_channels != 2
    ):
        raise UnhertzError("DrumSep config must describe six 44.1 kHz stereo drum stems.")
    # Bypass upstream's pickle loader; user-supplied checkpoints must remain data-only.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model_state_dict", state))
    if (
        not isinstance(state, dict)
        or not state
        or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
        )
    ):
        raise UnhertzError("DrumSep checkpoint does not contain a tensor state dictionary.")
    engine = MDX23CInference(
        model_path=None, config=config, device=device, model_name="drumsep-6stem"
    )
    engine.model.load_state_dict(state, strict=True)
    del state
    stems = engine.separate(
        audio.samples.T, sample_rate=audio.sample_rate, batch_size=1, progress=False
    )
    return {
        "hihat" if name == "hh" else name: Audio(samples.T, spec.sample_rate)
        for name, samples in stems.items()
    }


def separate(
    audio: Audio, spec: ModelSpec, checkpoint: Path, config: Path | None = None, device: str = "cpu"
) -> dict[str, Audio]:
    """Separate model-rate stereo PCM without normalization or encoding side effects."""
    import numpy as np

    if audio.sample_rate != spec.sample_rate or audio.samples.shape[0] != 2:
        raise UnhertzError(f"{spec.name} requires stereo PCM at {spec.sample_rate} Hz.")
    if audio.samples.shape[-1] < 2 or not np.isfinite(audio.samples).all():
        raise UnhertzError("Inference requires at least two finite audio frames.")
    if not checkpoint.is_file():
        raise UnhertzError(
            f"Checkpoint is missing: {checkpoint}. Download or supply the model first."
        )
    try:
        if spec.backend == "demucs":
            stems = _demucs(audio, spec, checkpoint, device)
        elif spec.backend == "mdxnet":
            stems = _mdxnet(audio, spec, checkpoint, config, device)
        else:
            raise UnhertzError(f"Unsupported inference backend: {spec.backend}.")
        if set(stems) != set(spec.stems):
            raise UnhertzError(f"{spec.name} returned unexpected stem names.")
        for name, stem in stems.items():
            if stem.samples.shape != audio.samples.shape or stem.sample_rate != audio.sample_rate:
                raise UnhertzError(f"{spec.name} returned a misaligned {name} stem.")
            if not np.isfinite(stem.samples).all():
                raise UnhertzError(f"{spec.name} returned NaN/Inf in the {name} stem.")
        return stems
    except UnhertzError:
        raise
    except ImportError as exc:
        instruction = (
            "Install 'unhertz[inference]'."
            if spec.backend == "demucs"
            else "Install the pinned mdxnet-infer dependency described in docs/MODELS.md."
        )
        raise UnhertzError(f"Missing inference dependency ({exc.name}). {instruction}") from exc
    except Exception as exc:
        if "out of memory" in str(exc).lower():
            raise UnhertzError(
                f"{spec.name} ran out of memory on {device}. Retry with --device cpu; "
                "close other applications if host memory is also limited."
            ) from exc
        raise UnhertzError(f"{spec.name} inference failed: {exc}") from exc
