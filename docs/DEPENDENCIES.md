# Validated runtime dependency inventory

Snapshot taken on 2026-11-27 from the Python 3.11 CPU inference environment.
This lists the resolved runtime dependency graph for Unhertz's inference extra plus the
commit-pinned MDX library, excluding development-only tools. Licence expressions come from
installed distribution metadata; bundled components retain their own notices. This inventory
is not a claim that the whole application, its weights, and its recordings share one licence.

No upstream model implementation was copied into Unhertz. Dependencies are installed separately.
Checkpoints and FFmpeg are separate artifacts; see [LICENSING.md](LICENSING.md).

| Distribution | Tested CPU version | Declared code licence |
| --- | --- | --- |
| anyio | 4.16.0 | MIT |
| audioread | 3.1.0 | MIT |
| certifi | 2026.11.20 | Mozilla Public License 2.0 (MPL 2.0) |
| cffi | 2.1.1 | MIT-0 |
| charset-normalizer | 3.5.3 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| cloudpickle | 3.1.3 | BSD-3-Clause |
| decorator | 5.3.2 | BSD-2-Clause |
| demucs | 4.1.0 | MIT License |
| einops | 0.8.2 | MIT License |
| filelock | 4.2.4 | MIT |
| fsspec | 2026.9.0 | BSD-3-Clause |
| h11 | 0.16.0 | MIT License |
| hf-xet | 1.8.0 | Apache-2.0 |
| httpcore2 | 2.16.2 | BSD-3-Clause |
| httpx2 | 2.16.2 | BSD-3-Clause |
| huggingface_hub | 2.5.0 | Apache Software License |
| idna | 3.20 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD License |
| joblib | 1.6.0 | BSD-3-Clause |
| julius | 0.2.8 | MIT License |
| lameenc | 1.9.0 | LGPL-3.0-or-later |
| lazy-loader | 0.6 | BSD-3-Clause |
| librosa | 0.11.0 | ISC License (ISCL) |
| llvmlite | 0.50.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| MarkupSafe | 3.0.3 | BSD-3-Clause |
| mdxnet-infer | 0.1.0 | MIT License |
| mpmath | 1.3.0 | BSD License |
| msgpack | 1.2.4 | Apache-2.0 |
| narwhals | 2.29.0 | MIT |
| networkx | 3.6.1 | BSD-3-Clause |
| numba | 0.68.1 | BSD License |
| numpy | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| platformdirs | 4.14.8 | MIT |
| pooch | 1.9.0 | BSD-3-Clause |
| pycparser | 3.12 | BSD-3-Clause |
| PyYAML | 6.0.4 | MIT License |
| requests | 2.34.2 | Apache Software License |
| safetensors | 0.8.0 | Apache Software License |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| scipy | 1.17.1 | BSD License |
| setuptools | 78.1.0 | MIT License |
| soundfile | 0.14.0 | BSD License |
| soxr | 1.1.0 | LGPL-2.1-or-later |
| sphn | 0.2.1 | Apache-2.0 (upstream LICENSE; wheel metadata omitted it) |
| sympy | 1.14.0 | BSD License |
| threadpoolctl | 3.8.0 | BSD-3-Clause |
| torch | 2.14.1+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| truststore | 0.10.5 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| urllib3 | 2.8.0 | MIT |

The MDX library is installed from commit `cb4779eedeca4f55ba498df8e234e2b5f4b90aaf`,
not merely selected by its unchanged `0.1.0` version string. Cache identity also records the
installed direct-source metadata.

The `sphn` licence was checked against [its upstream LICENSE](https://github.com/kyutai-labs/sphn/blob/main/LICENSE).
Notable separate terms include LGPL dependencies `lameenc` and `soxr`, MPL-covered components,
and PyTorch's bundled third-party notices. The system FFmpeg build may be GPL-enabled.
A redistributed standalone binary/container would require a separate review and preserved notices.

CUDA-enabled PyTorch additionally installs NVIDIA runtime libraries under their own terms;
they are not part of Unhertz's MIT source distribution. The GPU environment and validation
results are recorded in [QUALITY.md](QUALITY.md).

## CUDA runtime additions

The Python 3.11 CUDA environment uses PyTorch `2.14.1+cu126` and filelock `4.3.1`
(the CPU environment used `4.2.4`). Its additional resolved runtime packages are:

| Distribution | Version | Declared licence / notice |
| --- | --- | --- |
| cuda-bindings | 12.9.7 | LicenseRef-NVIDIA-SOFTWARE-LICENSE |
| cuda-pathfinder | 1.6.0 | Apache-2.0 |
| cuda-toolkit | 12.6.3 | See distribution licence files |
| nvidia-cublas-cu12 | 12.6.4.1 | NVIDIA Proprietary Software |
| nvidia-cuda-cupti-cu12 | 12.6.80 | NVIDIA Proprietary Software |
| nvidia-cuda-nvrtc-cu12 | 12.6.85 | NVIDIA Proprietary Software |
| nvidia-cuda-runtime-cu12 | 12.6.77 | NVIDIA Proprietary Software |
| nvidia-cudnn-cu12 | 9.10.2.21 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cufft-cu12 | 11.3.0.4 | NVIDIA Proprietary Software |
| nvidia-cufile-cu12 | 1.11.1.6 | NVIDIA Proprietary Software |
| nvidia-curand-cu12 | 10.3.7.77 | NVIDIA Proprietary Software |
| nvidia-cusolver-cu12 | 11.7.1.2 | NVIDIA Proprietary Software |
| nvidia-cusparse-cu12 | 12.5.4.2 | NVIDIA Proprietary Software |
| nvidia-cusparselt-cu12 | 0.7.1 | NVIDIA Proprietary Software |
| nvidia-nccl-cu12 | 2.29.3 | LicenseRef-NVIDIA-Proprietary |
| nvidia-nvjitlink-cu12 | 12.9.86 | LicenseRef-NVIDIA-Proprietary |
| nvidia-nvshmem-cu12 | 3.4.5 | LicenseRef-NVIDIA-Proprietary |
| nvidia-nvtx-cu12 | 12.6.77 | Apache 2.0 |
| triton | 3.8.0 | MIT |
