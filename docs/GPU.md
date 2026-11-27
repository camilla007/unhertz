# CUDA, without a driver reinstall as a personality trait

## This workstation

The host check on 2026-11-27 detected an NVIDIA GeForce RTX 4060 Laptop GPU,
8188 MiB VRAM, and NVIDIA driver 620.70.06 on Manjaro. The kernel driver and matching
userspace libraries are present. Inside the restricted Codex sandbox, GPU device nodes
are unavailable and `nvidia-smi` fails. Outside that sandbox, it succeeds.

That distinction matters: a failing sandbox probe is not evidence that the host driver
needs replacing. Run GPU inference from a normal host terminal, or an explicitly approved
execution context with GPU access. Environment variables cannot expose devices hidden by
the sandbox. No driver replacement or system CUDA toolkit installation is required for
the wheel-based setup below.

## Install into the project environment

Use a dedicated Python 3.11 environment. Do not install into system Python. From the repository:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch==2.14.1 \
  --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python '.[inference]'
uv pip install --python .venv/bin/python \
  'git+https://github.com/openmirlab/mdxnet-infer.git@cb4779eedeca4f55ba498df8e234e2b5f4b90aaf'
```

This is a CUDA 12.6 build listed in the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/).
The wheel supplies its CUDA runtime dependencies. A local `nvcc` compiler is not needed for these
prebuilt inference libraries. Do not infer compatibility with every GPU or PyTorch version from
this single configuration; actual tested versions and results belong in [QUALITY.md](QUALITY.md).
Large wheel transfers may need `UV_HTTP_TIMEOUT=180` and fewer concurrent downloads.

## Prove CUDA works before blaming the cymbals

From a host terminal:

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
.venv/bin/python - <<'PY'
import torch
print('PyTorch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
assert torch.cuda.is_available(), 'This environment cannot access CUDA'
print('GPU:', torch.cuda.get_device_name(0))
x = torch.ones((256, 256), device='cuda')
y = x @ x
torch.cuda.synchronize()
assert y[0, 0].item() == 256
print('CUDA allocation, kernel execution, and synchronization passed')
PY
```

Then obtain the models explicitly, subject to the licensing disclosure, and process a recording
you have permission to use:

```bash
.venv/bin/unhertz models download htdemucs --acknowledge-unclear-license
.venv/bin/unhertz models download drumsep-6stem --acknowledge-unclear-license
.venv/bin/unhertz song.wav --reduce cymbals:75 --device cuda --format flac
```

Run the optional real-model suite from [QUALITY.md](QUALITY.md) with `UNHERTZ_TEST_DEVICE=cuda`.
The tensor check proves GPU access, not separation correctness. Both tests matter.

## If it fails

- Host `nvidia-smi` succeeds but the sandbox fails: use the host terminal or approved GPU-enabled
  execution. Do not reinstall drivers to fix namespace isolation.
- `torch.version.cuda` is `None`: this environment has a CPU-only PyTorch wheel. Install the
  CUDA wheel into the same environment that runs `unhertz`.
- CUDA initialization fails: inspect the complete error, host GPU access, and installed wheel.
  `--device cuda` fails clearly; `--device auto` may choose CPU and reports that choice.
- GPU memory runs out: close other GPU applications or retry with `--device cpu`. Unhertz already
  uses split Demucs inference and DrumSep batch size one, with models loaded sequentially.
- Host memory runs out: use a shorter recording or more RAM. CPU inference still retains
  whole-track arrays; moving work off the GPU does not make that memory requirement disappear.

No automatic driver changes, service restarts, or silent retries on a different device occur.
