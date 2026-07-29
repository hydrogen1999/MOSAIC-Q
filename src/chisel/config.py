from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

def load_config(path: str | Path) -> dict[str, Any]:

    raw: Any = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"config at {path} must be a mapping, got {type(raw).__name__}")
    return {str(k): v for k, v in raw.items()}
