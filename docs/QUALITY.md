# Quality and validation

The cymbals should be the uncertain part, not the test report.

## Validation boundary

The real CPU separation and remix checks below have passed. Listening quality and broad hardware
compatibility are separate claims. Passing mocked tests proves application behavior, not neural
separation quality.

| Area | Evidence required | Current record |
| --- | --- | --- |
| Offline behavior | pytest with synthetic PCM and mocked inference | 127 passed on Python 3.11 and 3.12 |
| Formatting/lint | Ruff check and format check | Passed locally |
| Distribution | sdist/wheel build, metadata validation, content inspection | Final isolated build and Twine checks passed on Python 3.11 |
| Installed CLI | Fresh environment outside the checkout, help and model listing | Passed from final wheel outside checkout; no PyTorch installed |
| Full-song inference | Real pretrained backend on licensed real audio, decoded output checks | HTDemucs four- and six-source CPU and CUDA checks passed |
| Cymbal pipeline | Full mix to drums to six sub-stems, removal/reduction/isolation | CPU and CUDA checks passed; checkpoint licensing remains unresolved |
| GPU | Exact hardware, driver, PyTorch/CUDA build, successful processing | CUDA kernel check and all three real-model targets passed |
| GitHub Actions | Remote workflow result | Release commit passed Linux Python 3.11/3.12 and macOS CI |
| Publication | Authorized GitHub/PyPI release | Version 0.1.0 published to PyPI on 2026-11-27 through Trusted Publishing |

Packaging verification on 2026-11-27 built an isolated sdist and a wheel from that sdist with
setuptools 84.2.1; both passed Twine validation. Archive inspection found no weights or audio, and
the sdist included documentation and workflows. The wheel was installed into a fresh Python 3.11
virtual environment with NumPy 2.4.6, platformdirs 4.14.8, and filelock 4.3.1. From outside the
checkout, `unhertz --help`, `unhertz models`, and `pip check` passed, and importing the CLI did not
load PyTorch. The final wheel also completed a real FFmpeg zero-reduction export without ML dependencies.
These packaging checks are separate from the inference results below.


## Real CPU validation: 2026-11-27

The optional integration suite passed all three enabled targets: vocals, guitar, and cymbals.
Each target exercised removal, isolation, and 75% reduction through the CLI, using real pretrained
weights and verified cache reuse. Outputs were WAV/24-bit PCM, finite, stereo, 44.1 kHz, and exactly
12 seconds. Tests checked nonzero estimates and decoded samples against the independently formed
remix expression, including any export gain adjustment.

- Input: Karissa Hobbs, **Let's Go Fishin'**, CC BY 3.0, from the
  [Librosa fixture host](https://librosa.org/data/audio/Karissa_Hobbs_-_Lets_Go_Fishin.hq.ogg).
  [Attribution record](https://librosa.org/data/audio/Karissa_Hobbs_-_Lets_Go_Fishin.txt).
- Source OGG SHA-256: `85901bde0bc5f2cad28acb83487ccf99bd6908d7359f1a449fd799d8bebb3319`.
- Test excerpt: 30–42 seconds, decoded to stereo PCM24 WAV with FFmpeg.
- Excerpt SHA-256: `4ff6d62cb9730af665b29063581a23c1993adcdb3e24aaac001b97e46f76b4a5`.
- Runtime: Python 3.11.18, PyTorch 2.14.1+cpu, Demucs 4.1.0, NumPy 2.4.6,
  mdxnet-infer commit `cb4779eedeca4f55ba498df8e234e2b5f4b90aaf`, PyYAML 6.0.4.
- `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`; model hashes are listed in MODELS.md.
- Result: **3 passed**, 127 offline tests deselected; 72.25 seconds for this complete test run.
  This includes initialization, inference, cache operations, repeated exports, and validation;
  it is not a cross-model speed benchmark or a realtime claim.
- One upstream warning: MDX23C uses PyTorch's deprecated `stft(return_complex=False)` interface.
  It works in this tested version; future PyTorch upgrades need revalidation.

The recording and derived audio remain outside the repository and distributions. No subjective
listening result, SDR measurement, or claim about dense rock/metal quality follows from this run.

## Real CUDA validation: 2026-11-27

The same three real-model targets passed on the RTX 4060 Laptop GPU (8188 MiB VRAM), NVIDIA driver
620.70.06, PyTorch 2.14.1+cu126, CUDA runtime 12.6, and cuDNN 9.10.2. Kernel execution and
synchronization were verified before inference. All nine removal/isolation/reduction exports
passed decoded arithmetic checks. Result: **3 passed**, 127 offline tests deselected, 13.93 seconds
for this complete excerpt test run, with the same upstream STFT deprecation warning.

This was executed outside the sandbox, which cannot access the GPU device nodes. The existing
host driver was not changed. See [GPU.md](GPU.md) for reproducible setup and troubleshooting.
The checkpoint cache was independent of the CPU test cache; CPU estimates were not reused to
claim CUDA inference. These are bounded functional tests on the stated hardware, not a general
performance or quality benchmark.

## Full private-recording acceptance

Two user-supplied metal recordings were processed locally on the tested CUDA environment.
Both originals retained their exact SHA-256 hashes. Each produced separate PCM24 FLAC files for
cymbal removal, 75% reduction, and cymbal isolation. The music, derived files, source paths,
and detailed run reports are excluded from Git and distribution archives.

| Recording | Native format | Duration / decoded frames | Checks |
| --- | --- | --- | --- |
| A | Stereo MP3, 44.1 kHz | 222.328 seconds / 9,804,672 frames | All three FLAC outputs validated |
| B | Stereo MP3, 48 kHz | 495.627 seconds / 23,790,080 frames | All three FLAC outputs validated, including return from 44.1 kHz model domain |

The exported mixtures were compared against `original - fraction * isolated_estimate`, with the
reported uniform headroom gain applied. Maximum absolute PCM differences were below `4.2e-7`,
consistent with float32 arithmetic and 24-bit export quantization. These checks prove the selected
estimate was remixed correctly; they do not prove that the estimate contains only cymbals.

On these two runs, the first removal operation including inference/export took 24.15 and 59.70
seconds respectively. Cached reduction/isolation runs took 2.22–9.34 seconds. Observed CUDA peak
allocated memory was approximately 1,463 and 2,705 MiB; peak reserved memory was 1,832 and 3,114 MiB.
These are individual observations on the recorded configuration, not minimum hardware requirements
or a controlled performance benchmark. Output gain reductions were about 1.66–1.67 dB for A and
1.23 dB for B; the isolated estimates did not need gain reduction.

A full-length CPU attempt on A was deliberately interrupted before output publication after CUDA
became available. The completed full-length runs were CUDA runs; CPU coverage is the real excerpt
suite above. No subjective listening verdict is claimed. Compare the provided files before
judging cymbal leakage or damage to retained instruments.

## Release readiness

Version [0.1.0](https://pypi.org/project/unhertz/0.1.0/) was published on 2026-11-27 from tag
`v0.1.0`, commit `766ee6b92c8255f6b7a0d7850a7e187dc7128396`.
[CI](https://github.com/camilla007/unhertz/actions/runs/45973504491) passed on Linux Python 3.11/3.12
and macOS. The [Release workflow](https://github.com/camilla007/unhertz/actions/runs/45973746257)
passed its checks and published through the protected `pypi` environment using Trusted Publishing.

The public PyPI wheel was installed into a fresh Python 3.11 environment outside the checkout.
Dependency checks, `--version`, `--help`, and `models` passed. The downloaded wheel's Python source
matched the release checkout; both public archives passed SHA-256 verification against PyPI's
metadata and contained no recordings or model weights. These publication checks did not rerun
neural inference; the real CPU/CUDA evidence above remains the inference validation record.

Follow [RELEASING.md](RELEASING.md) for later releases. PyPI versions cannot be overwritten.

Checkpoint permissions remain unresolved for all three integrated models. This blocks a claim
of unrestricted commercial use or bundled-weight redistribution, regardless of the successful
technical tests. Original Unhertz code remains MIT licensed. Upstream STFT deprecation, whole-track
host RAM usage, and unassessed listening quality remain documented maintenance/quality limits.

## Offline regression suite

Install `.[dev]` and FFmpeg, then run:

```bash
python -m pytest
python -m ruff check src tests
python -m ruff format --check src tests
```

Ordinary CI installs no inference extras and downloads no models. Tests should cover parsing,
aliases and overlaps, incompatible operations, capability restrictions, native-rate mono/stereo
decoding, supported output codecs, finite PCM, alignment, multi-stem subtraction, percentages,
cache identity/integrity, failed downloads/inference, missing FFmpeg/CUDA, damaged audio, output
overwrite races, and cleanup. Expected arithmetic is calculated independently of the implementation.

## Optional real-model suite

Integration tests are marked `integration` and excluded from standard test runs. Install inference
dependencies, obtain the appropriate checkpoint subject to its terms, and use a short recording
you are authorized to process. Supply the input file and cache root containing the downloaded
models explicitly:

```bash
UNHERTZ_TEST_AUDIO=/path/to/authorized-excerpt.wav \
UNHERTZ_TEST_CACHE=/path/to/unhertz-cache \
UNHERTZ_TEST_DEVICE=cpu \
python -m pytest -m integration
```

`UNHERTZ_TEST_DEVICE` defaults to `cpu`; set it to `cuda` for an explicit CUDA run. The default
integration target is vocals. Also set `UNHERTZ_TEST_SIX_SOURCE=1` to exercise guitar with downloaded
HTDemucs six-source weights, and `UNHERTZ_TEST_DRUMSEP=1` to exercise cymbals with downloaded DrumSep
weights and the optional MDX dependency. Each enabled target runs removal, isolation, and 75%
reduction, validating output format and decoded arithmetic. Missing opt-in fixtures are skips,
not passes. These tests never fetch models or audio implicitly.

For a manual acceptance run, record the input source/licence/content hash, model/configuration
digests, exact dependency versions, device, duration, command, exit status, and decoded output
properties. Exercise removal, isolation, and reduction on the same real excerpt. Compare the
decoded output to the original and verify the reduction formula before encoding; do not use a
lossy MP3 sample comparison to assert exact PCM arithmetic.

Cymbal acceptance requires the actual six-component DrumSep pipeline. A successful four-stem
Demucs run proves no ability to distinguish a crash cymbal from a snare. Listen to both isolated
targets and residuals, concentrating on transients, vocal consonants, guitar sustain, stereo image,
and quiet passages. Record subjective observations as such; do not invent SDR or quality scores
without reference stems and a disclosed evaluation procedure.

## Release checklist

1. Run offline tests and Ruff checks; review failures and the complete diff.
2. Run available real-model checks and distinguish unavailable tests from passes.
3. Build with `python -m build`; validate metadata using `python -m twine check dist/*`.
4. Inspect wheel and sdist for source completeness and absence of checkpoints/audio/private files.
5. Install the built wheel into a fresh virtual environment; run its CLI outside the checkout.
6. Verify documentation examples against actual parser behavior and model availability.
7. Record limitations, dependency provenance, exact results, and outstanding blockers here.
8. Obtain explicit authorization before pushing, tagging, publishing, or creating a release.

## Known limits

Source separation may damage retained instruments and cannot guarantee complete cymbal removal.
The implementation retains whole-track arrays in host memory. MP3 re-encoding adds loss, export
headroom can reduce overall gain, metadata is not preserved, and multichannel audio is rejected.
Unknown DrumSep checkpoint licensing remains a release constraint regardless of technical success.
