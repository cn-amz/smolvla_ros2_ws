"""Locate the existing, unmodified SmolVLA implementation."""

from __future__ import annotations

import os
import sys
from pathlib import Path


DEFAULT_GELLO_ROOT = Path(os.environ.get(
    "SMOLVLA_GELLO_ROOT", "/home/kaly-guo/CodeSpcae/gello_teleop"
))


def add_gello_root(gello_root: str | Path | None = None) -> Path:
    root = Path(gello_root) if gello_root is not None else DEFAULT_GELLO_ROOT
    root = root.resolve()
    if not (root / "smolvla_edge_deploy").is_dir():
        raise RuntimeError(f"gello_root does not contain smolvla_edge_deploy: {root}")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    return root
