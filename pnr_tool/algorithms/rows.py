"""Placement-row helpers shared by placers, legalizers, tap/decap and CTS.

sky130_fd_sc_hd rows are 2.72 um tall on a 0.46 um site grid. Cells in even
rows are placed ``N`` (VGND rail at the bottom, VPWR at the top) and cells in
odd rows are flipped ``FS`` so neighbouring rows share a rail of the same net.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

_EPS = 1e-6


def site_width(design: Any, default: float = 0.46) -> float:
    tech = getattr(design, "tech", None) or {}
    return float(tech.get("site_width_um", default) or default)


def snap_up(x: float, origin: float, site: float) -> float:
    """Smallest site-grid coordinate >= ``x``."""
    if site <= 0:
        return float(x)
    return origin + math.ceil((float(x) - origin) / site - _EPS) * site


def snap_down(x: float, origin: float, site: float) -> float:
    """Largest site-grid coordinate <= ``x``."""
    if site <= 0:
        return float(x)
    return origin + math.floor((float(x) - origin) / site + _EPS) * site


def snap_nearest(x: float, origin: float, site: float) -> float:
    if site <= 0:
        return float(x)
    return origin + round((float(x) - origin) / site) * site


def width_in_sites(width: float, site: float) -> int:
    if site <= 0:
        return 0
    return max(1, int(math.ceil(float(width) / site - _EPS)))


def row_index(y: float, miny: float, row_h: float) -> int:
    return int(round((float(y) - float(miny)) / max(float(row_h), _EPS)))


def row_orientation(row: int) -> str:
    """``N`` on even rows, ``FS`` (flipped about X) on odd rows."""
    return "N" if int(row) % 2 == 0 else "FS"


def orientation_for_y(y: float, miny: float, row_h: float) -> str:
    return row_orientation(row_index(y, miny, row_h))


def rail_net(boundary: int) -> str:
    """Net of the follow-pin rail on row boundary ``boundary`` (0 = die bottom).

    Row 0 (N) has VGND at its bottom edge and VPWR at its top; row 1 (FS) is
    mirrored, so boundaries alternate VGND, VPWR, VGND, ...
    """
    return "VGND" if int(boundary) % 2 == 0 else "VPWR"


def mirror_local(lx: float, ly: float, w: float, h: float, orientation: str) -> tuple[float, float]:
    """Map a point in the cell's N frame to its placed frame (origin = lower-left)."""
    ori = str(orientation or "N").upper()
    if ori in ("FS", "S"):
        ly = h - ly
    if ori in ("FN", "S"):
        lx = w - lx
    return lx, ly


def placed_orientation(inst: Mapping[str, Any]) -> str:
    return str(inst.get("orientation") or "N")
