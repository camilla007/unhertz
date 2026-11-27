# Security policy

Report suspected vulnerabilities privately to camilla.buys@gmail.com. Include the affected version,
reproduction steps, impact, and a suggested mitigation where available. Do not include credentials,
private recordings, or model weights. The current `main` branch and latest published release are
the supported targets; there may not yet be a published release.

## Trust boundaries

Unhertz processes local files with FFmpeg and optional machine-learning libraries. Keep those
dependencies patched. Files, paths, and subprocess arguments must never be interpolated into shell
commands. The application does not bypass DRM or streaming-platform access controls.

Legacy PyTorch checkpoints may contain Python pickle data capable of executing code during loading.
Only use trusted checkpoints and configuration. A checksum proves identity relative to a digest;
it does not establish authorship, safety, or permission. The model registry distinguishes published
digests from locally computed integrity hashes. Review any upstream configuration before use.

Caches contain audio derivatives and model files. Store them on a private filesystem, avoid shared
writable cache roots, and clear stem caches when retention is inappropriate. Logs should never
include audio payloads, credentials, or full environment dumps.
