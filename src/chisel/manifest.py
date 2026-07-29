from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

def config_hash(config: dict[str, Any]) -> str:

    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return out.decode("utf-8").strip()

@dataclass(frozen=True)
class RunManifest:

    run_id: str
    seed: int
    config: dict[str, Any]
    config_hash: str
    git_sha: str | None
    python_version: str
    platform: str

    @classmethod
    def create(cls, config: dict[str, Any], seed: int) -> RunManifest:
        ch = config_hash(config)
        return cls(
            run_id=f"{ch}-s{seed}",
            seed=seed,
            config=config,
            config_hash=ch,
            git_sha=_git_sha(),
            python_version=sys.version.split()[0],
            platform=platform.platform(),
        )

    def write(self, results_dir: Path) -> Path:

        out = results_dir / self.run_id
        out.mkdir(parents=True, exist_ok=True)
        path = out / "manifest.json"
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True))
        return path
