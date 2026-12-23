"""Checks shared by the parser and its experiment consumer."""

from pathlib import Path


def has_text(path: Path) -> bool:
    """Return whether a UTF-8 file contains any non-whitespace text."""
    if not path.is_file():
        return False
    with path.open(encoding="utf-8-sig") as stream:
        return any(chunk.strip() for chunk in iter(lambda: stream.read(8192), ""))
