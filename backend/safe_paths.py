"""Join untrusted path segments onto a trusted directory."""

from __future__ import annotations

import os
from pathlib import Path


def safe_join(base: str | os.PathLike[str], *parts: str) -> Path:
    """Return ``base/parts`` as an absolute path strictly inside *base*.

    Raises :class:`ValueError` when the result would be *base* itself or outside
    it. The check is lexical and does not touch the disk, so callers that must
    also refuse symlinks still need to resolve the result.
    """
    root = os.path.abspath(base)
    full = os.path.normpath(os.path.join(root, *parts))
    if not full.startswith(root.rstrip(os.sep) + os.sep):
        raise ValueError("Path escapes its base directory.")
    if "\x00" in full:
        raise ValueError("Path contains a null byte.")
    return Path(full)
