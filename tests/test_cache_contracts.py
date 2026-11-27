"""Cache hits obey stage contracts and model leases protect a whole pipeline."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from unhertz.audio import Audio
from unhertz.cache import SCHEMA, Cache, cache_key, file_hash
from unhertz.exceptions import UnhertzError


def _stems():
    return {"vocals": Audio(np.full((2, 24), 0.25, dtype=np.float32), 44100)}


def _validate(stems):
    if set(stems) != {"vocals"}:
        raise UnhertzError("Unexpected stem names.")
    stem = stems["vocals"]
    if stem.sample_rate != 44100 or stem.samples.shape != (2, 24):
        raise UnhertzError("Wrong rate or alignment.")


@pytest.mark.parametrize("damage", ["metadata", "name", "rate", "shape", "channels"])
def test_semantically_corrupt_cache_recomputed(tmp_path, damage):
    cache = Cache(tmp_path)
    metadata = {"input": "original-content", "model": "htdemucs"}
    compute_calls = []

    def compute():
        compute_calls.append(True)
        return _stems()

    _, hit = cache.separation(metadata, compute, validate=_validate)
    assert not hit
    entry = cache.root / "separations" / cache_key({"schema": SCHEMA, **metadata})
    manifest_path = entry / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if damage == "metadata":
        manifest["metadata"]["input"] = "different-content"
    elif damage == "name":
        manifest["stems"]["bass"] = manifest["stems"].pop("vocals")
    elif damage == "rate":
        manifest["stems"]["vocals"]["sample_rate"] = 8000
    else:
        # Keep hashes and manifest self-consistent: the expected stage shape is
        # what detects a well-formed array belonging to the wrong inference.
        shape = (2, 23) if damage == "shape" else (1, 24)
        item = manifest["stems"]["vocals"]
        path = entry / item["file"]
        np.save(path, np.full(shape, 0.25, dtype=np.float32), allow_pickle=False)
        item["shape"] = list(shape)
        item["sha256"] = file_hash(path)
    manifest_path.write_text(json.dumps(manifest))
    (entry / "manifest.sha256").write_text(file_hash(manifest_path))

    repaired, hit = cache.separation(metadata, compute, validate=_validate)
    assert not hit
    assert len(compute_calls) == 2
    _validate(repaired)
    _, hit = cache.separation(metadata, compute, validate=_validate)
    assert hit
    assert len(compute_calls) == 2
    assert json.loads(manifest_path.read_text())["metadata"] == metadata
    assert not list(entry.parent.glob(".pending-*"))


def test_validator_rejects_new_results_before_cache_publication(tmp_path):
    cache = Cache(tmp_path)
    metadata = {"input": "song"}
    with pytest.raises(UnhertzError, match="Unexpected stem"):
        cache.separation(metadata, lambda: {"bass": _stems()["vocals"]}, validate=_validate)
    entry = cache.root / "separations" / cache_key({"schema": SCHEMA, **metadata})
    assert not entry.exists()
    _, hit = cache.separation(metadata, _stems, validate=_validate)
    assert not hit


def _checkpoint(cache, payload, filename):
    digest = hashlib.sha256(payload).hexdigest()
    directory = cache.root / "models" / digest
    directory.mkdir(parents=True)
    path = directory / filename
    path.write_bytes(payload)
    return digest, path, f"https://example.invalid/{filename}"


def test_model_leases_protect_future_stage_and_reentrant_checkpoint_reads(tmp_path):
    cache = Cache(tmp_path)
    artifacts = [
        _checkpoint(cache, b"full-song-weights", "full.safetensors"),
        _checkpoint(cache, b"drum-weights", "drums.ckpt"),
        _checkpoint(cache, b"drum-config", "drums.yaml"),
    ]
    digests = [item[0] for item in artifacts]
    # Include a duplicate to exercise overlap between stages without deadlock.
    with cache.hold_models([*reversed(digests), digests[0]]):
        digest, path, url = artifacts[0]
        assert cache.checkpoint(url, digest) == path
        with ThreadPoolExecutor(max_workers=1) as pool:
            cleared = pool.submit(lambda: Cache(tmp_path).clear(models=True)).result(timeout=5)
        assert cleared == (0, 3)
        # These represent the second stage, opened only after the first stage's
        # long inference and a concurrent cleanup attempt.
        for digest, path, url in artifacts[1:]:
            assert cache.checkpoint(url, digest) == path
            assert path.is_file()
    assert Cache(tmp_path).clear(models=True) == (3, 0)
    assert all(not path.exists() for _, path, _ in artifacts)


def test_model_leases_release_on_pipeline_failure(tmp_path):
    cache = Cache(tmp_path)
    digest, path, _ = _checkpoint(cache, b"weights", "model.safetensors")
    with pytest.raises(UnhertzError, match="inference failed"), cache.hold_models([digest]):
        raise UnhertzError("inference failed")
    assert Cache(tmp_path).clear(models=True) == (1, 0)
    assert not path.exists()


def test_corrupt_cache_entry_file_is_replaced(tmp_path):
    cache = Cache(tmp_path)
    metadata = {"input": "song"}
    entry = cache._entry("separations", cache_key({"schema": SCHEMA, **metadata}))
    entry.write_bytes(b"interrupted or corrupted directory entry")
    result, hit = cache.separation(metadata, _stems, validate=_validate)
    assert not hit
    _validate(result)
    assert entry.is_dir()
