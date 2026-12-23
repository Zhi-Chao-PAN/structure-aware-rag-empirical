"""Resolve writable data paths and diagnose missing optional dependencies."""

from importlib.util import find_spec
from pathlib import Path

_package_root = Path(__file__).resolve().parents[1]
# An editable checkout owns its data. A wheel never writes to site-packages.
PROJECT_ROOT = (
    _package_root if (_package_root / "pyproject.toml").is_file() else Path.cwd()
)


def require_extra(extra: str, *modules: str) -> None:
    """Check optional modules before downloads or model initialization."""
    missing = [name for name in modules if find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"Missing optional dependencies: {', '.join(missing)}. "
            f"From the repository root run python -m pip install '.[{extra}]' "
            "in a separate Python 3.10 or 3.11 environment. "
            "The demo and audit commands work with the default installation."
        )
