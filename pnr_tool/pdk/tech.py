"""Load tech parameters from cached sky130A_tech.json + OpenLane TCL hints."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict


def load_tech(cache_dir: Path) -> Dict[str, Any]:
    cache_dir = Path(cache_dir)
    tech_path = cache_dir / "sky130A_tech.json"
    if not tech_path.exists():
        raise FileNotFoundError(
            f"Missing {tech_path}. Run: python -m pnr_tool fetch-pdk"
        )
    tech = json.loads(tech_path.read_text(encoding="utf-8"))
    _fill_builtin_rc(tech)
    # Overlay any useful scalars found in OpenLane / open-pdks TCL
    for tcl in (
        cache_dir / "openlane" / "configuration" / "routing.tcl",
        cache_dir / "open-pdks" / "sky130" / "openlane" / "sky130_fd_sc_hd" / "config.tcl",
    ):
        if tcl.exists():
            _overlay_tcl(tech, tcl.read_text(encoding="utf-8", errors="ignore"))
    return tech


_LAYER_KEYS = (
    "width_um",
    "via_r_ohm",
    "sheet_r_ohm_sq",
    "r_per_um",
    "c_per_um",
    "pitch_um",
    "offset_um",
    "min_spacing_um",
    "via_size_um",
    "enclosure_um",
)


def _fill_builtin_rc(tech: dict) -> None:
    """Ensure width/via R/C fields exist on older cached tech JSON.

    Caches written before ``tech_version`` 2 stored sheet resistance (ohm/sq)
    under ``r_per_um`` and used non-sky130 pitches. Those layer values are
    replaced from the built-in table; newer caches only get missing keys filled.
    """
    from .fetch import TECH_VERSION, _builtin_sky130_tech

    builtin = _builtin_sky130_tech()
    stale = int(tech.get("tech_version", 1) or 1) < TECH_VERSION
    tech.setdefault("width_ref_um", builtin.get("width_ref_um", 0.14))
    layers = tech.setdefault("layers", {})
    for name, info in (builtin.get("layers") or {}).items():
        dest = layers.setdefault(name, {})
        for key in _LAYER_KEYS:
            if key in info:
                if stale:
                    dest[key] = info[key]
                else:
                    dest.setdefault(key, info[key])
    if stale:
        tech["tech_version"] = TECH_VERSION
    tech.setdefault("via_size_um", builtin.get("via_size_um", 0.15))
    tech.setdefault("enclosure_um", builtin.get("enclosure_um", 0.055))
    tech.setdefault("mfg_grid_um", builtin.get("mfg_grid_um", 0.005))


def _overlay_tcl(tech: dict, text: str) -> None:
    # Best-effort: set_voltage / FP_CORE_UTIL style vars are not critical;
    # pick up metal pitch-like set statements if present.
    for m in re.finditer(r"set\s+::env\((\w+)\)\s+\"?([^\n\"]+)\"?", text):
        key, val = m.group(1), m.group(2).strip()
        if key in ("VDD_PIN",):
            tech.setdefault("vdd_pin", val)
        if key in ("FP_CORE_UTIL",) and val.replace(".", "", 1).isdigit():
            tech["core_util"] = float(val)


def layer_nominal_width(tech: dict, layer: str) -> float:
    """Default drawn width of ``layer`` in um (falls back to ``width_ref_um``)."""
    info = (tech.get("layers") or {}).get(layer) or {}
    w = info.get("width_um")
    if w:
        return float(w)
    return float(tech.get("width_ref_um", 0.14))


def layer_rc_per_um(tech: dict, layer: str, width_um: float | None = None) -> tuple[float, float]:
    """Wire (R ohm/um, C F/um) for ``layer`` at ``width_um`` (default: nominal width).

    ``sheet_r_ohm_sq`` wins when present (R = Rs / W). Otherwise ``r_per_um`` is
    taken as the resistance per um at the layer's nominal width and scaled by
    nominal/actual width. ``c_per_um`` is likewise scaled by actual/nominal width.
    """
    info = (tech.get("layers") or {}).get(layer) or {}
    w_nom = layer_nominal_width(tech, layer)
    w = float(width_um) if width_um else w_nom
    w = max(w, 1e-9)
    sheet = info.get("sheet_r_ohm_sq")
    if sheet is not None:
        r = float(sheet) / w
    else:
        r = float(info.get("r_per_um", 0.893)) * (w_nom / w)
    c = float(info.get("c_per_um", 0.17e-15)) * (w / max(w_nom, 1e-9))
    return r, c
