"""Static model capabilities and provenance; importing this module loads no ML code."""

from collections.abc import Iterable
from dataclasses import dataclass

from .exceptions import UnhertzError


@dataclass(frozen=True)
class ModelSpec:
    name: str
    stems: tuple[str, ...]
    backend: str
    author: str
    source_url: str
    checkpoint_url: str
    checkpoint_sha256: str
    checkpoint_license: str
    code_license: str = "MIT"
    sample_rate: int = 44100
    config_url: str | None = None
    config_sha256: str | None = None


DRUM_STEMS = ("kick", "snare", "toms", "hihat", "ride", "crash")
ALIASES = {
    "hh": ("hihat",),
    "vox": ("vocals",),
    "guitars": ("guitar",),
    "cymbals": ("hihat", "ride", "crash"),
}
_DRUM_URL = "https://github.com/openmirlab/mdxnet-infer/releases/download/weights-drumsep-v1/"
_DRUM_FILE = "aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059"
MODELS = {
    "htdemucs": ModelSpec(
        name="htdemucs",
        stems=("drums", "bass", "other", "vocals"),
        backend="demucs",
        author="Meta / Alexandre Défossez, Simon Rouard, Francisco Massa",
        source_url="https://github.com/adefossez/demucs",
        checkpoint_url="https://huggingface.co/adefossez/HTDemucs/resolve/"
        "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003/955717e8.safetensors",
        checkpoint_sha256="d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd",
        checkpoint_license="Unknown: upstream author states weight licensing is unclear",
    ),
    "htdemucs_6s": ModelSpec(
        name="htdemucs_6s",
        stems=("drums", "bass", "other", "vocals", "guitar", "piano"),
        backend="demucs",
        author="Meta / Alexandre Défossez, Simon Rouard, Francisco Massa",
        source_url="https://github.com/adefossez/demucs",
        checkpoint_url="https://huggingface.co/adefossez/HTDemucs-6s/resolve/"
        "3c5ee475be622df764938de97e4281a7b07ffa58/5c90dfd2.safetensors",
        checkpoint_sha256="d2a1745f0744721f6b8ca5bf469b67c651ea5ed1b52998cab033b2158609d411",
        checkpoint_license="Unknown: author warns of non-commercial training-data restrictions",
    ),
    "drumsep-6stem": ModelSpec(
        name="drumsep-6stem",
        stems=DRUM_STEMS,
        backend="mdxnet",
        author="aufr33 and jarredou; inference by OpenMIRLab / ZFTurbo / KUIELab",
        source_url="https://github.com/openmirlab/mdxnet-infer",
        checkpoint_url=_DRUM_URL + _DRUM_FILE + ".ckpt",
        checkpoint_sha256="d2a4aa53eb584d21eead358a4e66d1882ad182911be018f052b5da73be9096d0",
        checkpoint_license="Unknown: original authors have not documented permissions",
        config_url=_DRUM_URL + _DRUM_FILE + ".yaml",
        config_sha256="17d1649a227f841165bdb4c11a42082898192a1ea3ceab7e7e0b9293d6589dd6",
    ),
}


def get_model(name: str) -> ModelSpec:
    """Look up a concrete model, never substituting a different capability."""
    try:
        return MODELS[name]
    except KeyError:
        raise UnhertzError(
            f"Unknown model {name!r}. Run 'unhertz models' to list models."
        ) from None


def list_models() -> tuple[ModelSpec, ...]:
    return tuple(MODELS.values())


def resolve_targets(targets: str | Iterable[str]) -> tuple[str, ...]:
    """Expand instrument aliases while rejecting ambiguous overlapping requests."""
    tokens = targets.split(",") if isinstance(targets, str) else list(targets)
    available = {stem for spec in MODELS.values() for stem in spec.stems}
    resolved: list[str] = []
    for token in tokens:
        token = token.strip().lower()
        if not token:
            raise UnhertzError("Instrument lists must not contain empty names.")
        for stem in ALIASES.get(token, (token,)):
            if stem not in available:
                raise UnhertzError(
                    f"Unsupported instrument {token!r}. Run 'unhertz --list-instruments'."
                )
            if stem in resolved:
                raise UnhertzError(
                    f"Instrument {stem!r} is requested more than once or via aliases."
                )
            resolved.append(stem)
    if not resolved:
        raise UnhertzError("Select at least one instrument.")
    if "drums" in resolved and requires_drumsep(resolved):
        raise UnhertzError("Do not combine 'drums' with its individual drum instruments.")
    return tuple(resolved)


def requires_drumsep(targets: Iterable[str]) -> bool:
    return bool(set(targets).intersection(DRUM_STEMS))


def select_model(targets: Iterable[str], model: str = "auto") -> ModelSpec:
    """Choose the full-song stage; drum components require a later DrumSep stage."""
    required = {"drums" if stem in DRUM_STEMS else stem for stem in targets}
    if model == "auto":
        model = "htdemucs_6s" if required.intersection({"guitar", "piano"}) else "htdemucs"
    spec = get_model(model)
    if spec.backend != "demucs":
        raise UnhertzError(
            f"{model} expects an isolated drum track, not a full song. "
            "Use --model auto; drum separation runs automatically when needed."
        )
    unsupported = required.difference(spec.stems)
    if unsupported:
        raise UnhertzError(f"Model {model} cannot separate: {', '.join(sorted(unsupported))}.")
    return spec
