"""Stage caching keyed on settings and inputs.

Each cached output gets a sidecar `<output>.key` holding a hash of the config
section that produced it plus the size and mtime of its input file. A stage
is reused only when that hash still matches, so editing a threshold in
config.yaml reruns that stage and everything downstream, and nothing else.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any


def file_sig(path: str) -> dict[str, Any]:
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size,
            "mtime_ns": st.st_mtime_ns}


def _digest(parts: dict[str, Any]) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def is_fresh(out_path: str, parts: dict[str, Any]) -> bool:
    key_path = out_path + ".key"
    if not (os.path.exists(out_path) and os.path.exists(key_path)):
        return False
    with open(key_path, "r", encoding="utf-8") as f:
        return f.read().strip() == _digest(parts)


def mark(out_path: str, parts: dict[str, Any]) -> None:
    with open(out_path + ".key", "w", encoding="utf-8") as f:
        f.write(_digest(parts))
