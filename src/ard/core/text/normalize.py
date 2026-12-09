"""Text normalization (LLD §7.1)."""

from __future__ import annotations

import re
import unicodedata

__all__ = ["normalize"]

_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFC, every whitespace run -> one space, stripped."""
    return _SPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()
