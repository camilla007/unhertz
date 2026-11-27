"""Cache correctness without model downloads or pickle deserialization."""

import hashlib
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError

import numpy as np
import pytest
from filelock import FileLock

from unhertz.audio import Audio
from unhertz.cache import Cache, cache_key, file_hash
from unhertz.exceptions import UnhertzError


def stems():
    return {"vocals": Audio(np.full((2, 20), 0.25, dtype=np.float32), 44100)}


def entry_for(cache):
    return next(path for path in (cache.root / "separations").iterdir() if path.is_dir())


def test_cache_key_order_and_inference_configuration():
    assert cache_key({"model": "a", "seed": 0}) == cache_key({"seed": 0, "model": "a"})
    assert cache_key({"seed": 0}) != cache_key({"seed": 1})
    with pytest.raises(ValueError):
        cache_key({"seed": float("nan")})


def test_cache_roundtrip_and_distinct_configuration(tmp_path):
    cache = Cache(tmp_path)
    calls = 0

    def compute():
        nonlocal calls
        calls += 1
        return stems()

    first, hit = cache.separation({"model": "a"}, compute)
    assert not hit
    second, hit = cache.separation({"model": "a"}, compute)
    assert hit and calls == 1
    np.testing.assert_array_equal(first["vocals"].samples, second["vocals"].samples)
    cache.separation({"model": "b"}, compute)
    assert calls == 2


@pytest.mark.parametrize("damage", ["checksum", "manifest", "shape", "path", "symlink"])
def test_invalid_cache_is_recomputed(tmp_path, damage):
    cache = Cache(tmp_path / "cache")
    metadata = {"model": "test"}
    cache.separation(metadata, stems)
    entry = entry_for(cache)
    manifest_path = entry / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if damage == "checksum":
        (entry / "0.npy").write_bytes(b"corruption")
    elif damage == "manifest":
        manifest_path.write_text("{broken")
    elif damage == "shape":
        manifest["stems"]["vocals"]["shape"] = [2, 999]
        manifest_path.write_text(json.dumps(manifest))
    elif damage == "path":
        manifest["stems"]["vocals"]["file"] = "../../outside.npy"
        manifest_path.write_text(json.dumps(manifest))
    else:
        outside = tmp_path / "outside.npy"
        outside.write_bytes((entry / "0.npy").read_bytes())
        (entry / "0.npy").unlink()
        (entry / "0.npy").symlink_to(outside)
    _, hit = cache.separation(metadata, stems)
    assert not hit
    _, hit = cache.separation(metadata, stems)
    assert hit
    assert not list(entry.parent.glob(".pending-*"))


def test_malformed_manifest_container_recomputed(tmp_path):
    cache = Cache(tmp_path)
    cache.separation({}, stems)
    (entry_for(cache) / "manifest.json").write_text('{"schema":1,"stems":["vocals"]}')
    _, hit = cache.separation({}, stems)
    assert not hit


def test_truncated_npy_recomputed_even_with_matching_digest(tmp_path):
    cache = Cache(tmp_path)
    cache.separation({}, stems)
    entry = entry_for(cache)
    npy = entry / "0.npy"
    npy.write_bytes(b"")
    manifest_path = entry / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["stems"]["vocals"]["sha256"] = file_hash(npy)
    manifest_path.write_text(json.dumps(manifest))
    _, hit = cache.separation({}, stems)
    assert not hit


def test_concurrent_same_key_computed_once(tmp_path):
    cache = Cache(tmp_path)
    barrier = threading.Barrier(2)
    count = 0

    def compute():
        nonlocal count
        count += 1
        return stems()

    def run():
        barrier.wait(timeout=5)
        return cache.separation({"model": "a"}, compute)[1]

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run(), range(2)))
    assert sorted(results) == [False, True]
    assert count == 1


def test_cache_symlink_directory_rejected(tmp_path):
    cache = Cache(tmp_path / "cache")
    cache.root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (cache.root / "separations").symlink_to(outside, target_is_directory=True)
    with pytest.raises(UnhertzError, match="symlink"):
        cache.separation({}, stems)


def test_compute_failure_leaves_no_partial_cache(tmp_path):
    cache = Cache(tmp_path)

    def compute():
        raise UnhertzError("inference failed")

    with pytest.raises(UnhertzError, match="inference failed"):
        cache.separation({}, compute)
    assert not any(path.is_dir() for path in (cache.root / "separations").iterdir())


def test_checkpoint_download_once_and_checksum(tmp_path, monkeypatch):
    payload = b"trusted weights"
    sha256 = hashlib.sha256(payload).hexdigest()
    calls = 0

    def download(*args, **kwargs):
        nonlocal calls
        calls += 1
        return io.BytesIO(payload)

    monkeypatch.setattr("unhertz.cache.urlopen", download)
    cache = Cache(tmp_path)
    url = "https://example.invalid/weights.ckpt"
    path = cache.checkpoint(url, sha256, download=True)
    assert path.read_bytes() == payload
    assert cache.checkpoint(url, sha256) == path
    assert calls == 1
    path.write_bytes(b"corrupt")
    with pytest.raises(UnhertzError, match="checksum"):
        cache.checkpoint(url, sha256)


@pytest.mark.parametrize("failure", ["network", "digest"])
def test_download_failure_is_atomic_and_cleans_temp(tmp_path, monkeypatch, failure):
    def download(*args, **kwargs):
        if failure == "network":
            raise URLError("offline")
        return io.BytesIO(b"wrong checkpoint")

    monkeypatch.setattr("unhertz.cache.urlopen", download)
    cache = Cache(tmp_path)
    with pytest.raises(UnhertzError, match="download failed|checksum failed"):
        cache.checkpoint("https://example.invalid/weights.ckpt", "0" * 64, download=True)
    assert list((cache.root / "models" / ("0" * 64)).iterdir()) == []


def test_inspect_clear_and_active_entry_lock(tmp_path):
    cache = Cache(tmp_path)
    cache.separation({}, stems)
    info = cache.info()
    assert info["separations"] == 1 and info["models"] == 0 and info["bytes"] > 0
    with FileLock(str(entry_for(cache)) + ".lock"):
        assert cache.clear(stems=True) == (0, 1)
    assert cache.clear(stems=True) == (1, 0)
    assert cache.info()["bytes"] == 0
