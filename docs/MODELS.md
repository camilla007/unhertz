# Models: know what you are asking to leave

The registry describes real model capabilities, not instruments we would like a model to recognize.
Availability of an adapter is separate from its validation status; see [QUALITY.md](QUALITY.md).

| Registry name | Input | Estimated stems | Inference library |
| --- | --- | --- | --- |
| `htdemucs` | Full mix | drums, bass, other, vocals | Demucs 4.1.0 |
| `htdemucs_6s` | Full mix | drums, bass, other, vocals, guitar, piano | Demucs 4.1.0 |
| `drumsep-6stem` | Isolated/estimated drum track | kick, snare, toms, hihat, ride, crash | pinned mdxnet-infer |

`other` is a residual source class, not a promise to identify every unlisted instrument. Four-stem
HTDemucs cannot isolate guitar, piano, or individual cymbals. Six-stem HTDemucs separates guitar and
piano; it still does not separate drum components. `--model auto` selects a full-song model by the
requested capabilities. Drum-component requests add the DrumSep stage automatically.

## Why these implementations

[Demucs](https://github.com/adefossez/demucs) provides Python inference and chunked Hybrid Transformer
Demucs models. The original [facebookresearch repository](https://github.com/facebookresearch/demucs)
is archived; the author's repository and published model artifacts are the current reference used
here. This project calls its inference API and does not vendor its implementation.

[openmirlab/mdxnet-infer](https://github.com/openmirlab/mdxnet-infer) exposes an in-process MDX23C
adapter with a six-component DrumSep configuration. Pin the reviewed revision rather than a moving
branch:

```bash
python -m pip install 'git+https://github.com/openmirlab/mdxnet-infer.git@cb4779eedeca4f55ba498df8e234e2b5f4b90aaf'
```

Its code derives from MDX23C work associated with ZFTurbo and KUIELab; the DrumSep checkpoint is
credited to aufr33 and jarredou. The inference code's MIT licence does not establish the original
checkpoint permissions. A mirror is a download location, not a licensing authority.

Broad wrappers such as [audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
and training-oriented [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)
are useful research references. Unhertz uses the smaller direct adapters to keep PCM boundaries,
gain restoration, model selection, and checkpoint acquisition explicit. Adding a wrapper alone
would not establish better cymbal separation or clearer weight licensing.

[inagoy/drumsep](https://github.com/inagoy/drumsep) is another credible drum-only separator using
Hybrid Demucs, but its kick/snare/cymbals/toms outputs do not distinguish hi-hat, ride, and crash.
It therefore cannot satisfy the individual cymbal API. Upstream MDX parity tests against a pinned
ZFTurbo implementation provide useful inference evidence, but are not Unhertz real-music validation.

[LarsNet](https://github.com/polimi-ispl/larsnet) is another credible drum separator. Its authors
provide five source estimates (kick, snare, toms, hi-hat, combined crash/ride cymbals) and explicitly
license the weights CC BY-NC 4.0. It has clearer noncommercial terms, but cannot independently
isolate crash and ride. It is researched, not integrated. No cross-model quality ranking is claimed.

| Candidate | Installation/maintenance evidence | CPU/GPU and constraints | Decision |
| --- | --- | --- | --- |
| Author-maintained Demucs | Published 4.1.0, Python >=3.10; maintainer warns of slow development | PyTorch CPU/CUDA, chunked inference; whole-track RAM grows with duration | Integrate four/six-source variants |
| OpenMIRLab MDX23C | Maintained Git installation, historical PyPI snapshots; Python >=3.10 | CPU/CUDA, six distinct drum outputs, approximately 3-second overlapping chunks in pinned config | Integrate pinned optional dependency |
| LarsNet | Research repository with standalone inference scripts and five U-Nets | CPU/CUDA; no independent ride/crash output; weights CC BY-NC | Document alternative, no adapter |
| MSST / audio-separator | Broad training/inference frameworks supporting many models | More architectures/dependencies and export behavior to constrain | Avoid adding a second generic inference framework |

Checkpoint sizes are download costs, not working-memory requirements. Measurements in QUALITY.md
cover only Unhertz's tested configurations; upstream benchmark numbers are not our benchmarks.

## Checkpoint provenance

### HTDemucs four-stem

- Authors: Meta / Alexandre Défossez, Simon Rouard, Francisco Massa.
- Code: [adefossez/demucs](https://github.com/adefossez/demucs), MIT.
- Checkpoint: [author model card](https://huggingface.co/adefossez/HTDemucs). The pinned card provides
  no separate licence; the author's repository README explicitly states that weight licensing is unclear.
  Unhertz treats the checkpoint permissions as unresolved.
- Download: [955717e8.safetensors, pinned revision](https://huggingface.co/adefossez/HTDemucs/resolve/cbc8a9b1a87023b7fd74e7b3412e6321c0eab003/955717e8.safetensors).
- SHA-256: `d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd`.

### HTDemucs six-stem

- Authors/code licence: as above.
- Checkpoint: [author model card](https://huggingface.co/adefossez/HTDemucs-6s). The author's README
  describes unclear weight licensing and a likely non-commercial restriction for this variant;
  the pinned model card provides no separate checkpoint licence.
- Download: [5c90dfd2.safetensors, pinned revision](https://huggingface.co/adefossez/HTDemucs-6s/resolve/3c5ee475be622df764938de97e4281a7b07ffa58/5c90dfd2.safetensors).
- SHA-256: `d2a1745f0744721f6b8ca5bf469b67c651ea5ed1b52998cab033b2158609d411`.

### MDX23C DrumSep six-stem

- Checkpoint authors: aufr33 and jarredou; inference adapter by OpenMIRLab.
- Code: MIT; checkpoint licence: **unknown**. Commercial and non-commercial permission are both
  unestablished here. Do not redistribute these weights based on this project's MIT licence.
- Mirror: [weights-drumsep-v1 release](https://github.com/openmirlab/mdxnet-infer/releases/tag/weights-drumsep-v1).
- Checkpoint filename: `aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059.ckpt`.
- Checkpoint SHA-256: `d2a4aa53eb584d21eead358a4e66d1882ad182911be018f052b5da73be9096d0`.
- Configuration filename: `aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059.yaml`.
- Configuration SHA-256: `17d1649a227f841165bdb4c11a42082898192a1ea3ceab7e7e0b9293d6589dd6`.
- Original licensing uncertainty is disclosed in the
  [upstream README](https://github.com/openmirlab/mdxnet-infer/blob/cb4779eedeca4f55ba498df8e234e2b5f4b90aaf/README.md).

`unhertz models download drumsep-6stem --acknowledge-unclear-license` explicitly opts into obtaining
the mirrored checkpoint/configuration. This flag grants no rights. Alternatively use trusted
compatible local files via `--drum-checkpoint` and `--drum-config`. Registry downloads verify
SHA-256; custom files are content-hashed for cache identity, which is not independent verification.
The same acknowledgement is required when downloading either HTDemucs checkpoint.

## Resources and compatibility

Inference reference versions are Python 3.11/3.12 and Demucs 4.1.0. PyTorch is an optional heavy
dependency. Install a CUDA-enabled PyTorch build appropriate to your environment if needed; the
application detects CUDA availability and does not repair drivers. CPU execution is supported by
the adapters but may be slow. The MDX adapter is a separately installed optional dependency.

Do not infer memory requirements or quality from checkpoint file size. Overlap/chunk inference
limits device working memory; decoded mixtures and stems still occupy host RAM for the whole
track. No minimum GPU memory, realtime throughput, or quality score is claimed without a recorded
measurement. On CUDA OOM retry `--device cpu`, and free host memory if that also fails.
