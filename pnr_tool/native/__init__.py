"""Optional native (C++/pybind11) kernels with pure-Python fallbacks.

The extension ``pnr_tool._pnr_native`` is built by ``pip install -e .`` when
a C++ compiler and pybind11 are available. If the build failed, or the
environment variable ``PNR_NO_NATIVE=1`` is set, every caller uses its
pure-Python path instead; both paths give the same results.
"""

from __future__ import annotations

import os
from typing import Any, Optional

_native: Optional[Any] = None
_reason = ""

if os.environ.get("PNR_NO_NATIVE", "").strip() not in ("", "0", "false", "False"):
    _reason = "disabled by PNR_NO_NATIVE"
else:
    try:
        from pnr_tool import _pnr_native as _native  # type: ignore[attr-defined,no-redef]
    except Exception as exc:  # pragma: no cover - depends on the build
        _native = None
        _reason = f"not built ({type(exc).__name__}: {exc})"


_droute: Optional[Any] = None
if _native is not None:
    try:
        from pnr_tool import _pnr_droute as _droute  # type: ignore[attr-defined,no-redef]
    except Exception:  # pragma: no cover - depends on the build
        _droute = None


def droute() -> Optional[Any]:
    """The compiled detailed-router kernel, or None (pure-Python mirror is used)."""
    return _droute


def native() -> Optional[Any]:
    """The compiled module, or None when the fallback is in use."""
    return _native


def available() -> bool:
    return _native is not None


def status() -> str:
    return "native C++ kernels" if _native is not None else f"pure Python ({_reason})"
