# Architecture

Unhertz is one Python process with FFmpeg subprocesses for audio transport. Neural-network
inference calls library APIs in-process. There is no server, background queue, database, or shell
command wrapper pretending to be a model implementation.

## Data flow

1. Parse one operation, expand aliases, and reject overlapping or unsupported target stems.
2. Choose a model by capability and verify local checkpoint identity before inference.
3. Decode the first input audio stream to finite float32 PCM, retaining original rate and channels.
4. Adapt mono to stereo and resample to the model's 44.1 kHz domain where needed.
5. Separate full-song stems. Only drum-component targets require the second DrumSep stage.
6. Restore selected estimates to the original rate, channel layout, and frame count.
7. Subtract unwanted contributions from the original mixture, or sum selected estimates for isolation.
8. Apply only the uniform gain needed for export headroom, encode to a temporary output, validate
   its full decode, then publish the file atomically with overwrite protection.

Model output is checked against declared names, channel count, rate, length, and finite samples.
Subtraction requires matching time bases; a stem of arbitrary duration is not made valid by simply
padding or truncating it. Small, explainable round-trip resampling differences are handled at the
audio boundary. Keep the original mixture as the source of retained content.

## PCM and remix contract

`Audio` contains a float32 NumPy array shaped `(channels, frames)` plus an integer sample rate.
Only mono and stereo are accepted. Multichannel audio is rejected rather than silently downmixed.
NaN and Inf are errors. Inference estimates retain the mixture's gain reference; independently
normalizing stems before remixing would make subtraction incorrect.

For target estimates `s_i` and reduction fractions `r_i`, removal/reduction computes
`output = original - sum(r_i * s_i)`. A 75% reduction uses `r_i = 0.75`; removal uses `1.0`.
Isolation computes the sum of selected estimates. The separator residual stays in the original
mixture. Estimates need not sum perfectly to the original, and subtraction cannot restore content
that the separator has mistakenly assigned to an unwanted stem.

WAV and FLAC export 24-bit PCM. MP3 requests up to 320 kbps (the encoder reduces this for lower-rate
MPEG variants) and reserves 1 dB of sample-peak headroom. Supported MP3 rates are 8, 11.025, 12, 16,
22.05, 24, 32, 44.1, and 48 kHz. Other rates, including 96 kHz, are rejected rather than silently
resampled; choose WAV/FLAC or explicitly resample the source first.
Uniform gain reduction prevents sample clipping without silently applying a compressor. This is
not a true-peak guarantee for lossy MP3 reconstruction. Source metadata is not copied to exports.

## Model boundary

The static registry records actual stems, authorship, source URLs, digests, and licensing. It is
available without loading PyTorch. Adapters load dependencies and model weights only for inference.
Full-song selection uses four-stem HTDemucs unless guitar or piano requires HTDemucs six-stem.
DrumSep accepts the estimated drum stem, never the original full mix as an interchangeable input.

HTDemucs loads published safetensors with validated architecture metadata. DrumSep loads a tensor
state dictionary with PyTorch's restricted `weights_only=True` loader and safe YAML configuration;
the upstream pickle-loading path is bypassed. Model versions and inference defaults are part of
separation-cache identity. Changes affecting audio require a cache-version/configuration change.

## Files, cache, and failure recovery

Checkpoints and stem caches are stored in a versioned platform user-cache root. Separation identity
includes input content, checkpoint/configuration digests, model identity, and inference settings.
Final reduction amounts and output codec do not belong in that key.

Stem entries use NumPy arrays with pickling disabled plus a JSON manifest, shape/rate validation,
and SHA-256 integrity checks. Per-entry locks serialize writers; temporary directories prevent
partially written entries from being accepted. Corrupt stems are recomputed. Checkpoint downloads
are streamed to temporary files and published only after matching the registry's SHA-256.

Output encoding uses a temporary file beside the destination. Without `--force`, atomic no-clobber
creation prevents another process's output from being overwritten between checking and writing.
With `--force`, replacement is atomic. Before publication, FFmpeg decodes the complete encoded file
to temporary PCM. Its rate, channels, frame count, and finite sample values are checked; the PCM
inspection reads bounded chunks instead of allocating another full-track array. Allow temporary
disk space for decoded float32 audio as well as the encoded output. Temporary audio and failed
output files are cleaned up.

Model inference chunks limit GPU work but this release still holds full decoded audio and stem
arrays in host memory. It is intended for individual tracks, not arbitrary-length recording
archives. A long file may exhaust host memory even when individual GPU chunks fit.
