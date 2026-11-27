# Licensing and provenance

Unhertz's original source code is MIT licensed; see [LICENSE](../LICENSE). That licence covers
neither music you process nor every model you might load. No model checkpoint or example recording
is bundled in the Python distribution.

## Checkpoints are a separate question

The pinned HTDemucs Hugging Face model cards provide no separate checkpoint licence. The
[author's current Demucs README](https://github.com/adefossez/demucs#license) explicitly says:
"The license of the weights is not clear" and explains research-only training-data restrictions.
It also describes the six-source variant as likely subject to a non-commercial licence. This
evidence does not establish MIT or commercially unrestricted weights. Unhertz
treats both HTDemucs checkpoints as having unresolved permissions and requires explicit download
acknowledgement.

The six-stem DrumSep checkpoint's original authors have not documented an adequate licence in the
reviewed sources. It must not be described as MIT, commercially unrestricted, or even automatically
permitted for non-commercial use. An upstream inference README's suggestion is not a grant from
the checkpoint owner.

The project provides explicit acquisition and local-checkpoint configuration without redistributing
weights. `--acknowledge-unclear-license` means the user has chosen to obtain that artifact;
it does not solve the permissions problem. A fully unrestricted installed inference experience
remains blocked until appropriate checkpoint permissions are established or licensed alternatives
are validated.

See [MODELS.md](MODELS.md) for author attribution, code and checkpoint sources, pinned downloads,
SHA-256 values, and restrictions for each integrated model. Digests provide integrity, not a
licence, safety review, or guarantee about training-data rights.

## Dependency inventory

The following direct dependencies are used as libraries; their code is not copied into Unhertz.
Version ranges are declared in `pyproject.toml`. Downstream distributions retain their own notices.

| Component | Role | Upstream licence/reference |
| --- | --- | --- |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | PCM arrays and arithmetic | BSD-3-Clause; bundled components have additional notices |
| [platformdirs](https://github.com/tox-dev/platformdirs/blob/main/LICENSE) | User cache location | MIT |
| [filelock](https://github.com/tox-dev/filelock/blob/main/LICENSE) | Cache write serialization | MIT in the verified 4.3.1 installation; older releases used Unlicense |
| [Demucs](https://github.com/adefossez/demucs/blob/main/LICENSE) | Optional full-song inference | MIT |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | Optional tensor inference | BSD-style; distributed components carry additional notices |
| [safetensors](https://github.com/huggingface/safetensors/blob/main/LICENSE) | Data-only HTDemucs weights | Apache-2.0 |
| [mdxnet-infer](https://github.com/openmirlab/mdxnet-infer) | Optional drum sub-stem inference | MIT code; checkpoint licence separate |
| [FFmpeg](https://ffmpeg.org/legal.html) | External decoder/resampler/encoder | LGPL/GPL and build-dependent terms; not bundled |
| [setuptools](https://github.com/pypa/setuptools) | Build backend | MIT |
| [build](https://github.com/pypa/build) | Development/build tool | MIT |
| [pytest](https://github.com/pytest-dev/pytest) | Development tests | MIT |
| [Ruff](https://github.com/astral-sh/ruff) | Development lint/format | MIT |
| [Twine](https://github.com/pypa/twine) | Distribution metadata validation | Apache-2.0 |

Inference dependencies bring transitive libraries and sometimes platform-specific native binaries.
The table is a direct-dependency inventory, not a legal certification of every possible resolved
environment. Before distributing a bundled application/container, record the exact installed
versions and all transitive licence notices, including the selected PyTorch/CUDA and FFmpeg builds.
Ordinary PyPI wheels contain Unhertz's code and metadata, not those external binaries or checkpoints.
The resolved CPU inference environment is recorded in [DEPENDENCIES.md](DEPENDENCIES.md), including
the transitive LGPL/MPL components and the source-verified `sphn` licence.

## Recordings

Use recordings you own or are authorized to process. Changing a mix does not remove the original
recording's copyright, platform terms, or attribution obligations. Test fixtures committed to this
repository must be synthetic or carry explicit redistribution permission and attribution.
