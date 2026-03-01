"""File operations with conflict resolution."""

import os
import shutil
from pathlib import Path


def safe_copy(src: str, dest_dir: str) -> str:
    """Copy a file to dest_dir, resolving name conflicts.

    If a file with the same name exists, appends _1, _2, etc.

    Returns:
        The final destination path.
    """
    os.makedirs(dest_dir, exist_ok=True)
    dest = _resolve_conflict(src, dest_dir)
    shutil.copy2(src, dest)
    return dest


def safe_move(src: str, dest_dir: str) -> str:
    """Move a file to dest_dir, resolving name conflicts.

    Returns:
        The final destination path.
    """
    os.makedirs(dest_dir, exist_ok=True)
    dest = _resolve_conflict(src, dest_dir)
    shutil.move(src, dest)
    return dest


def _resolve_conflict(src: str, dest_dir: str) -> str:
    """Find a non-conflicting filename in dest_dir."""
    name = Path(src).stem
    ext = Path(src).suffix
    dest = os.path.join(dest_dir, f"{name}{ext}")

    if not os.path.exists(dest):
        return dest

    counter = 1
    while True:
        dest = os.path.join(dest_dir, f"{name}_{counter}{ext}")
        if not os.path.exists(dest):
            return dest
        counter += 1
