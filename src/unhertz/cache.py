"""Verified, content-addressed local artifacts. No pickles, no hidden downloads."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
from filelock import FileLock, Timeout
from platformdirs import user_cache_dir

from unhertz.audio import Audio
from unhertz.exceptions import UnhertzError

SCHEMA = 1
KEY = re.compile(r"[0-9a-f]{64}\Z")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_key(metadata: dict) -> str:
    return hashlib.sha256(
        json.dumps(metadata, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


class Cache:
    def __init__(self, root: Path | None = None):
        self.root = (root or Path(user_cache_dir("unhertz"))).expanduser().absolute() / "v1"
        self._model_locks: dict[str, FileLock] = {}

    def _model_lock(self, digest: str) -> FileLock:
        entry = self._entry("models", digest)
        return self._model_locks.setdefault(digest, FileLock(str(entry) + ".lock", timeout=600))

    @contextmanager
    def hold_models(self, digests: list[str]):
        """Keep selected weights alive while inference loads either pipeline stage."""
        with ExitStack() as stack:
            for digest in sorted(set(digests)):
                stack.enter_context(self._model_lock(digest))
            yield

    def _area(self, name: str) -> Path:
        path = self.root / name
        if self.root.is_symlink() or path.is_symlink():
            raise UnhertzError(f"Refusing a symlinked cache directory: {path}")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _entry(self, area: str, key: str) -> Path:
        if not KEY.fullmatch(key):
            raise UnhertzError("Invalid cache entry identifier.")
        entry = self._area(area) / key
        if entry.is_symlink():
            raise UnhertzError(f"Refusing a symlinked cache entry: {entry}")
        return entry

    def separation(
        self,
        metadata: dict,
        compute: Callable[[], dict[str, Audio]],
        validate: Callable[[dict[str, Audio]], None] | None = None,
    ) -> tuple[dict, bool]:
        key = cache_key({"schema": SCHEMA, **metadata})
        entry = self._entry("separations", key)
        with FileLock(str(entry) + ".lock", timeout=600):
            cached = self._read_stems(entry, metadata)
            if cached is not None and validate is not None:
                try:
                    validate(cached)
                except UnhertzError:
                    cached = None
            if cached is not None:
                return cached, True
            stems = compute()
            if validate is not None:
                validate(stems)
            if not stems:
                raise UnhertzError("The separator returned no stems.")
            with tempfile.TemporaryDirectory(prefix=".pending-", dir=entry.parent) as temporary:
                work = Path(temporary)
                manifest = {"schema": SCHEMA, "metadata": metadata, "stems": {}}
                for index, (name, audio) in enumerate(sorted(stems.items())):
                    samples = np.asarray(audio.samples)
                    if samples.ndim != 2 or not np.isfinite(samples).all():
                        raise UnhertzError(f"Cannot cache invalid stem: {name}")
                    filename = f"{index}.npy"
                    np.save(work / filename, samples, allow_pickle=False)
                    manifest["stems"][name] = {
                        "file": filename,
                        "sha256": file_hash(work / filename),
                        "shape": list(samples.shape),
                        "sample_rate": audio.sample_rate,
                    }
                (work / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                (work / "manifest.sha256").write_text(
                    file_hash(work / "manifest.json"), encoding="ascii"
                )
                if entry.is_dir():
                    shutil.rmtree(entry)
                elif entry.exists():
                    entry.unlink()
                os.replace(work, entry)
            return stems, False

    @staticmethod
    def _read_stems(entry: Path, metadata: dict) -> dict[str, Audio] | None:
        try:
            if (entry / "manifest.json").is_symlink():
                return None
            digest_path = entry / "manifest.sha256"
            if digest_path.is_symlink() or digest_path.read_text(encoding="ascii") != file_hash(
                entry / "manifest.json"
            ):
                return None
            manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
            if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
                return None
            if not isinstance(manifest.get("stems"), dict) or not manifest["stems"]:
                return None
            if manifest.get("metadata") != metadata:
                return None
            result = {}
            for name, item in manifest["stems"].items():
                if not isinstance(name, str) or not isinstance(item, dict):
                    return None
                filename = item["file"]
                if not re.fullmatch(r"[0-9]+\.npy", filename):
                    return None
                path = entry / filename
                if path.is_symlink() or file_hash(path) != item["sha256"]:
                    return None
                samples = np.load(path, allow_pickle=False)
                if not isinstance(samples, np.ndarray):
                    if hasattr(samples, "close"):
                        samples.close()
                    return None
                if list(samples.shape) != item["shape"]:
                    return None
                result[name] = Audio(samples, item["sample_rate"])
            return result
        except (OSError, EOFError, ValueError, KeyError, TypeError, UnhertzError):
            return None

    def checkpoint(self, url: str, sha256: str, *, download: bool = False) -> Path:
        entry = self._entry("models", sha256)
        filename = Path(urlparse(url).path).name
        if not filename or filename in {".", ".."}:
            raise UnhertzError("Invalid checkpoint URL.")
        destination = entry / filename
        with self._model_lock(sha256):
            if destination.is_file() and not destination.is_symlink():
                if file_hash(destination) == sha256:
                    return destination
                if not download:
                    raise UnhertzError(
                        "Cached checkpoint checksum failed. Download the model again."
                    )
            if not download:
                raise UnhertzError(
                    "Model weights are missing. Use 'unhertz models download MODEL "
                    "--acknowledge-unclear-license' or supply a local checkpoint."
                )
            entry.mkdir(exist_ok=True)
            try:
                with tempfile.NamedTemporaryFile(
                    dir=entry, prefix=".download-", delete=False
                ) as out:
                    temporary = Path(out.name)
                    try:
                        request = Request(url, headers={"User-Agent": "unhertz/0.1.0"})
                        with urlopen(request, timeout=60) as response:
                            shutil.copyfileobj(response, out, length=1024 * 1024)
                        out.flush()
                        os.fsync(out.fileno())
                    except BaseException:
                        temporary.unlink(missing_ok=True)
                        raise
                try:
                    if file_hash(temporary) != sha256:
                        raise UnhertzError(
                            "Downloaded model checksum failed; the file was discarded."
                        )
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
            except (OSError, URLError) as exc:
                raise UnhertzError(
                    f"Model download failed. Check network access and retry: {exc}"
                ) from exc
        return destination

    def info(self) -> dict:
        result = {"path": str(self.root), "models": 0, "separations": 0, "bytes": 0}
        for area in ("models", "separations"):
            directory = self.root / area
            if not directory.exists() or directory.is_symlink():
                continue
            for entry in directory.iterdir():
                if not KEY.fullmatch(entry.name) or not entry.is_dir() or entry.is_symlink():
                    continue
                result[area] += 1
                result["bytes"] += sum(
                    path.stat().st_size
                    for path in entry.iterdir()
                    if path.is_file() and not path.is_symlink()
                )
        return result

    def clear(self, *, models: bool = False, stems: bool = False) -> tuple[int, int]:
        removed = busy = 0
        for area, selected in (("models", models), ("separations", stems)):
            if not selected:
                continue
            directory = self._area(area)
            for entry in directory.iterdir():
                if not KEY.fullmatch(entry.name) or not entry.is_dir() or entry.is_symlink():
                    continue
                try:
                    with FileLock(str(entry) + ".lock", timeout=0):
                        shutil.rmtree(entry)
                        removed += 1
                except Timeout:
                    busy += 1
        return removed, busy
