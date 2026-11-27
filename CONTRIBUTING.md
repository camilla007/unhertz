# Contributing

Small, explicit changes are welcome. The instruments already provide enough complexity.

## Local setup

Use Python 3.11 or 3.12 and install FFmpeg with `ffprobe` on `PATH`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check src tests
python -m ruff format --check src tests
python -m build
python -m twine check dist/*
```

Standard tests use deterministic synthetic audio and mocked inference. They must not download
checkpoints, access streaming services, or require a GPU. Mark real-model tests `integration`;
run them explicitly with `python -m pytest -m integration` after configuring the local fixtures
described in [QUALITY.md](docs/QUALITY.md).

## Engineering rules

- Keep inference imports lazy: `unhertz --help` must work without PyTorch.
- Preserve the original signal's timing and gain before subtracting an estimated stem.
- Never invent stem capabilities or substitute frequency filtering for source separation.
- Do not silently overwrite source files or outputs, or accept non-finite PCM values.
- Treat cache entries as untrusted input and writes as interruptible.
- Add focused tests for behavior and failure recovery, including affected neighboring operations.
- Document checkpoint provenance independently of an inference library's source licence.
- Never commit copyrighted audio, model weights, credentials, or generated distributions.

Use the Ruff settings in `pyproject.toml`, conventional readable Python, and small functions. A new
framework should first explain why a function was insufficient.

## Releases

Before release, complete the checklist in [QUALITY.md](docs/QUALITY.md), update the version and
changelog, and verify a clean wheel installation outside the checkout. Inspect both wheel and
source archive for weights, audio, and accidental local files.

Publishing requires explicit maintainer authorization. The release workflow runs manually against
an existing `vVERSION` tag, verifies that its version matches `pyproject.toml`, and publishes with
GitHub Trusted Publishing. Configure a protected `pypi` GitHub environment with required reviewers,
then register the PyPI trusted publisher for owner `camilla007`, repository `unhertz`, workflow
`release.yml`, environment `pypi`. Do not create a long-lived PyPI token. No GitHub release is
created automatically. Repository/PyPI configuration is an external setup step, not accomplished
by adding this workflow file.

Follow [the release walkthrough](docs/RELEASING.md) for the exact publisher fields and first-release
steps. A normal push runs CI; it does not publish to PyPI.
