import json
from pathlib import Path

from mosaic_q.manifest import RunManifest, config_hash

def test_config_hash_is_key_order_independent() -> None:
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})

def test_config_hash_changes_with_content() -> None:
    assert config_hash({"a": 1}) != config_hash({"a": 2})

def test_manifest_write_records_seed_and_hash(tmp_path: Path) -> None:
    manifest = RunManifest.create(config={"experiment": "smoke"}, seed=7)
    assert manifest.seed == 7
    assert manifest.run_id.endswith("-s7")

    path = manifest.write(tmp_path)
    assert path.exists()

    data = json.loads(path.read_text())
    assert data["seed"] == 7
    assert data["config_hash"] == manifest.config_hash
    assert data["config"] == {"experiment": "smoke"}
