# Unhertz

> **Music has layers. Some of them are mistakes.**

A Python CLI for politely informing unwanted instruments that their services are no longer
required. Unhertz estimates instrument stems with pretrained models, then removes, reduces, or
isolates the parts you select. Your guitarist remains blissfully unaware.

The main ambition is cymbal removal from fully mixed rock and metal. That needs a drum sub-stem
model; an ordinary four-stem separator cannot tell a ride from a snare merely because we ask nicely.

**Release status:** [0.1.0 is available on PyPI](https://pypi.org/project/unhertz/0.1.0/) as an initial alpha, with real CPU and CUDA inference verified for vocals, guitar,
and the six-stem cymbal pipeline. See [quality and validation](docs/QUALITY.md) for the
tested boundary. Model code and checkpoint permissions are separate: the six-stem DrumSep weights
have unclear licensing. Demucs's author also explicitly says its weights' licensing is unclear.
Read [model licensing](docs/LICENSING.md) before downloading or
supplying a checkpoint; no commercially unrestricted installed model experience is claimed.

## Install the eviction notice

Use Python 3.11 or 3.12 for inference. Install [FFmpeg](https://ffmpeg.org/download.html), including
`ffprobe`, and make both executables available on `PATH`. Ubuntu/Debian: `sudo apt install ffmpeg`;
macOS with Homebrew: `brew install ffmpeg`.

To install version 0.1.0 from PyPI into its own virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install 'unhertz[inference]==0.1.0'
unhertz --help
unhertz models
```

For a source checkout instead:

```bash
git clone https://github.com/camilla007/unhertz.git
cd unhertz
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install '.[inference]'
unhertz --help
unhertz models
```

In a new terminal, run `source .venv/bin/activate` from the checkout before using `unhertz`.
If another environment is active, you can use `./.venv/bin/unhertz` directly. A
`command not found` error usually means the environment containing Unhertz is not active.

The basic installation, `python -m pip install unhertz` (or `python -m pip install .` from source), includes audio processing and the CLI without
PyTorch or model inference dependencies. Help and model listings do not load neural networks.
No checkpoint ships in the wheel.

Model acquisition is explicit. Review the provenance and permissions in `unhertz models` and
[MODELS.md](docs/MODELS.md), then download the model you need:

```bash
unhertz models download htdemucs --acknowledge-unclear-license
```

You can instead supply a trusted compatible local HTDemucs safetensors checkpoint with
`--checkpoint`. All registry downloads require an acknowledgement of the unresolved checkpoint
permissions; the flag does not grant a licence.

## Ask an instrument to leave

With the full-song model installed:

```bash
unhertz song.mp3 --remove vocals
unhertz song.flac --remove bass
unhertz song.wav --remove drums --output without-drums.flac
unhertz song.mp3 --isolate vocals
unhertz song.mp3 --reduce vocals:75
```

`--reduce vocals:75` subtracts 75% of the estimated vocal contribution, leaving approximately 25%.
These are percentages, not decibels. Percentages must be between 0 and 100.

For guitar separation, obtain and select the six-stem full-song model:

```bash
unhertz models download htdemucs_6s --acknowledge-unclear-license
unhertz song.mp3 --model htdemucs_6s --remove guitar,bass
```

Pick one operation: `--remove`, `--isolate`, or `--reduce`. Comma-separated instruments select
multiple stems. Unsupported instruments fail explicitly. There is no secret EQ fallback.

## The cymbals have been asked to leave

Cymbal operations need the optional MDX23C DrumSep adapter in addition to the full-song separator.
Its checkpoint licensing remains unresolved. Real CPU and CUDA removal, reduction, and isolation checks
are recorded in [QUALITY.md](docs/QUALITY.md); listening quality on dense metal remains unverified.

```bash
python -m pip install 'git+https://github.com/openmirlab/mdxnet-infer.git@cb4779eedeca4f55ba498df8e234e2b5f4b90aaf'
unhertz models download drumsep-6stem --acknowledge-unclear-license
unhertz song.mp3 --remove cymbals
unhertz song.mp3 --remove hihat,ride,crash
unhertz song.mp3 --reduce cymbals:75
unhertz song.mp3 --isolate kick
unhertz song.mp3 --isolate crash
```

For your own trusted compatible weights, use `--drum-checkpoint /path/model.ckpt` and
`--drum-config /path/model.yaml`. Only use trusted checkpoints and configurations. Unhertz uses restricted loading rather than
the upstream unrestricted pickle path; see [SECURITY.md](SECURITY.md).

The download acknowledgement records your choice to obtain weights whose permissions have not
been established here. It does not grant a licence or establish permission for non-commercial use.

| Alias | Meaning |
| --- | --- |
| `cymbals` | `hihat`, `ride`, and `crash` together |
| `hh` | `hihat` |
| `vox` | `vocals` |
| `guitars` | `guitar`, when the selected model supports it |

Inspect capabilities with `unhertz models` or `unhertz song.mp3 --list-instruments`.

## Your track is safe. Your mixing decisions remain under review.

MP3, WAV, and FLAC inputs are decoded to floating-point PCM; processing does not create lossy
intermediate MP3s. Export WAV or FLAC for lossless delivery, or MP3 for convenience:

```bash
unhertz song.mp3 --remove vocals --format wav
unhertz song.mp3 --reduce cymbals:75 --format flac
unhertz song.flac --reduce cymbals:75 --format mp3
unhertz song.flac --isolate vocals --output vocals.mp3
unhertz song.mp3 --remove vocals --output revised.mp3 --force
```

MP3 export uses up to 320 kbps and preserves standard MP3 sample rates from 8 through 48 kHz.
Rates such as 96 kHz require WAV/FLAC output or an explicit source resample. Before saving, the
complete encoded output is decoded and checked in bounded chunks. Allow temporary disk space for
float32 PCM as well as the output file; this check catches damaged or truncated encodes.

By default the input extension is preserved: removal/reduction creates `song_unhertz.mp3`, and
vocal isolation creates `song_vocals.mp3`. Existing outputs are refused unless you pass `--force`.
Keep your source recording; separation is an estimate, not time travel.

Removal subtracts estimated unwanted audio from the original mixture. It does not blindly add
all other stems and assume they reconstruct the original. Cymbal processing first estimates drums,
then estimates drum sub-stems. Leakage and artifacts can occur at both stages, especially with
distorted guitars, dense masters, and cymbal wash. Reduction often sounds more natural than total
removal. MP3 output requires another lossy encode; choose WAV or FLAC when evaluating quality.

## CPU, GPU, and the passage of time

`--device auto` prefers available CUDA and reports a CPU fallback. Use `--device cpu` explicitly
for CPU inference or `--device cuda` to require CUDA. PyTorch must match your driver and hardware;
follow the [official installer](https://pytorch.org/get-started/locally/). Unhertz does not install
drivers or promise every PyTorch/CUDA combination works. On an out-of-memory error, retry on CPU.
See [CUDA setup and troubleshooting](docs/GPU.md) for environment installation, GPU access checks,
and a real CUDA kernel check before model inference.

Progress, selected models/devices, and elapsed time go to stderr; the saved path goes to stdout.
`--quiet` suppresses ordinary status, and `--verbose` enables diagnostic detail. No terminal
animation will audition for a role in your CI logs.

## Cache, without the archaeology

Checkpoints and reusable separation results live in the platform's user cache directory, outside
the repository. `--cache-dir` selects another root. Changing reduction percentages reuses the same
separation; changing input content, checkpoint identity, or inference settings does not.

```bash
unhertz cache info
unhertz cache clear --stems
unhertz cache clear --models
unhertz song.mp3 --remove vocals --no-cache
```

`--no-cache` disables separation reuse; it does not make model weights disposable. Cache content
may contain your decoded music and extracted stems: protect it as you would the original files.

## Contribute, preferably in tune

See [CONTRIBUTING.md](CONTRIBUTING.md), [architecture](docs/ARCHITECTURE.md), and
[ROADMAP.md](ROADMAP.md). Local files are the supported input path. Streaming-service URLs do not
magically contain downloadable audio, and URL ingestion is deferred.

Maintainers: follow the [PyPI release setup](docs/RELEASING.md) to configure Trusted Publishing.

Original Unhertz code is [MIT licensed](LICENSE). Dependencies, FFmpeg builds, model checkpoints,
and recordings retain their own terms; see [LICENSING.md](docs/LICENSING.md).

Created by Camilla Buys. The audio survived. The cymbals are appealing the decision.
