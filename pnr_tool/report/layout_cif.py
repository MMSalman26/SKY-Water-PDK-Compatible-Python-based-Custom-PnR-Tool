"""CIF dump of inflated metals, vias, and LEF OBS for Magic/KLayout."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from pnr_tool.checkers.drc import MetalRect, collect_drc_geometry
from pnr_tool.design.object import DesignObject

# CIF user unit: 0.001 um (1 nm)
_SCALE = 1000.0

_LAYER_MAP = {
    "li1": "LIP",
    "met1": "MET1",
    "met2": "MET2",
    "met3": "MET3",
    "met4": "MET4",
    "met5": "MET5",
}


def _cif_box(bbox: tuple) -> str:
    x1, y1, x2, y2 = bbox
    cx = int(round((x1 + x2) * 0.5 * _SCALE))
    cy = int(round((y1 + y2) * 0.5 * _SCALE))
    length = max(1, int(round(abs(x2 - x1) * _SCALE)))
    width = max(1, int(round(abs(y2 - y1) * _SCALE)))
    return f"B {length} {width} {cx} {cy};"


def _cif_boxes(rects: List[MetalRect]) -> List[str]:
    """Vectorised :func:`_cif_box` (np.rint rounds half-to-even like round())."""
    if len(rects) < 64:
        return [_cif_box(r.bbox) for r in rects]
    b = np.array([r.bbox for r in rects], dtype=float)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    cx = np.rint((x1 + x2) * 0.5 * _SCALE).astype(np.int64)
    cy = np.rint((y1 + y2) * 0.5 * _SCALE).astype(np.int64)
    length = np.maximum(1, np.rint(np.abs(x2 - x1) * _SCALE).astype(np.int64))
    width = np.maximum(1, np.rint(np.abs(y2 - y1) * _SCALE).astype(np.int64))
    return [
        f"B {l} {w} {x} {y};"
        for l, w, x, y in zip(length.tolist(), width.tolist(), cx.tolist(), cy.tolist())
    ]


def write_cif(
    design: DesignObject,
    path: Path,
    config: Optional[Dict[str, Any]] = None,
    geometry: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a CIF file Magic/KLayout can read (inflated wires + vias + OBS).

    ``geometry`` is the dict ``run_drc(..., geometry_out=...)`` filled; passing
    it skips collecting the same geometry a second time.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    geom = geometry if geometry else collect_drc_geometry(design, config or {})
    lines: List[str] = [
        "(CIF 2.0);",
        f"(Generator pnr_tool DRC dump {design.name});",
        "DS 1 1 1;",
        f"9 {design.name};",
    ]
    by_layer: Dict[str, List[MetalRect]] = {}
    for r in list(geom["wires"]) + list(geom["vias"]) + list(geom["obs"]):
        by_layer.setdefault(r.layer, []).append(r)
    for layer, rects in sorted(by_layer.items()):
        cif_l = _LAYER_MAP.get(layer, layer.upper().replace("-", "")[:8])
        lines.append(f"L {cif_l};")
        lines.extend(_cif_boxes(rects))
    lines.append("DF;")
    lines.append("C 1;")
    lines.append("E")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
