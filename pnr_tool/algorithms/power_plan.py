"""VDD/VSS power planning: core ring + straps (physical, not from netlist)."""

from __future__ import annotations

from typing import Any, Dict, List

from pnr_tool.algorithms.rows import rail_net
from pnr_tool.design.object import DesignObject


def plan_power(design: DesignObject, config: Dict[str, Any]) -> Dict[str, Any]:
    """Build ``design.power_grid`` with VPWR/VGND ring and strap segments."""
    pcfg = config.get("power", {})
    pitch = float(pcfg.get("strap_pitch_um", 20.0))
    ring_inset = float(pcfg.get("ring_inset_um", 1.0))
    vdd_layer = str(pcfg.get("vdd_layer", "met5"))
    vss_layer = str(pcfg.get("vss_layer", "met4"))
    follow_layer = str(pcfg.get("follow_pin_layer", "met1"))
    ring_w = float(pcfg.get("ring_width_um", 1.6))
    strap_w = float(pcfg.get("strap_width_um", 0.8))
    follow_w = float(pcfg.get("follow_pin_width_um", 0.48))
    width_ref = float(pcfg.get("width_ref_um", 0.48))

    minx, miny, maxx, maxy = (float(v) for v in design.die_area)
    # Inset ring slightly inside die
    x0, y0 = minx + ring_inset, miny + ring_inset
    x1, y1 = maxx - ring_inset, maxy - ring_inset
    if x1 <= x0 or y1 <= y0:
        x0, y0, x1, y1 = minx, miny, maxx, maxy

    segs: List[Dict[str, Any]] = []

    def add(
        net: str,
        layer: str,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        role: str,
        width_um: float,
    ) -> None:
        # never draw below the layer's minimum width (sky130 met5 is 1.6 um)
        min_w = float(((design.tech or {}).get("layers") or {}).get(layer, {}).get("width_um") or 0.0)
        width_um = max(float(width_um), min_w)
        segs.append(
            {
                "net": net,
                "layer": layer,
                "x1": ax,
                "y1": ay,
                "x2": bx,
                "y2": by,
                "role": role,
                "width_um": width_um,
            }
        )

    layout = str(pcfg.get("strap_layout", "interleaved"))
    layers_t = (design.tech or {}).get("layers") or {}

    def min_sp(layer: str) -> float:
        return float((layers_t.get(layer) or {}).get("min_spacing_um") or 0.3)

    if layout == "legacy":
        # Core rings: VDD on met5, VSS slightly inset on met4 (old abstraction)
        add("VPWR", vdd_layer, x0, y0, x1, y0, "ring", ring_w)
        add("VPWR", vdd_layer, x1, y0, x1, y1, "ring", ring_w)
        add("VPWR", vdd_layer, x1, y1, x0, y1, "ring", ring_w)
        add("VPWR", vdd_layer, x0, y1, x0, y0, "ring", ring_w)
        inset = min(2.0, (x1 - x0) * 0.05, (y1 - y0) * 0.05)
        sx0, sy0, sx1, sy1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
        add("VGND", vss_layer, sx0, sy0, sx1, sy0, "ring", ring_w)
        add("VGND", vss_layer, sx1, sy0, sx1, sy1, "ring", ring_w)
        add("VGND", vss_layer, sx1, sy1, sx0, sy1, "ring", ring_w)
        add("VGND", vss_layer, sx0, sy1, sx0, sy0, "ring", ring_w)
        # VDD straps vertical on met5, VSS horizontal on met4 (both against the
        # layer's preferred direction).
        x = x0 + pitch
        while x < x1 - pitch * 0.5:
            add("VPWR", vdd_layer, x, y0, x, y1, "strap", strap_w)
            x += pitch
        y = y0 + pitch * 0.5
        while y < y1 - pitch * 0.25:
            add("VGND", vss_layer, x0, y, x1, y, "strap", strap_w)
            y += pitch
    else:
        # pdngen-style: two concentric rings (VPWR outer, VGND inner), each
        # with its horizontal sides on the horizontal strap layer and its
        # vertical sides on the vertical one, so a ring side never runs on the
        # same layer across a strap of the other net. Straps follow each
        # layer's preferred direction in VPWR/VGND pairs and stay clear of the
        # parallel ring sides; every follow-pin rail crosses straps of its own
        # net (via stack) all along the row.
        v_layer = str(pcfg.get("vertical_strap_layer", "met4"))
        h_layer = str(pcfg.get("horizontal_strap_layer", "met5"))
        rw_h = max(ring_w, float((layers_t.get(h_layer) or {}).get("width_um") or 0.0))
        rw_v = max(ring_w, float((layers_t.get(v_layer) or {}).get("width_um") or 0.0))
        gap = max(min_sp(h_layer), min_sp(v_layer))
        ring_pitch = max(rw_h, rw_v) + gap
        rings = []
        for k, net in enumerate(("VPWR", "VGND")):
            rx0, ry0 = x0 + max(rw_v, rw_h) / 2 + k * ring_pitch, y0 + max(rw_v, rw_h) / 2 + k * ring_pitch
            rx1, ry1 = x1 - max(rw_v, rw_h) / 2 - k * ring_pitch, y1 - max(rw_v, rw_h) / 2 - k * ring_pitch
            if rx1 - rx0 < 2 * ring_pitch or ry1 - ry0 < 2 * ring_pitch:
                break
            rings.append((net, rx0, ry0, rx1, ry1))
            add(net, h_layer, rx0 - rw_v / 2, ry0, rx1 + rw_v / 2, ry0, "ring", rw_h)
            add(net, h_layer, rx0 - rw_v / 2, ry1, rx1 + rw_v / 2, ry1, "ring", rw_h)
            add(net, v_layer, rx0, ry0 - rw_h / 2, rx0, ry1 + rw_h / 2, "ring", rw_v)
            add(net, v_layer, rx1, ry0 - rw_h / 2, rx1, ry1 + rw_h / 2, "ring", rw_v)
        if rings:
            _n, ix0, iy0, ix1, iy1 = rings[-1]
            ox0, oy0, ox1, oy1 = rings[0][1], rings[0][2], rings[0][3], rings[0][4]
        else:
            ix0, iy0, ix1, iy1 = x0, y0, x1, y1
            ox0, oy0, ox1, oy1 = x0, y0, x1, y1
        # strap centrelines must clear the inner ring's parallel side
        sx_lo = ix0 + rw_v / 2 + min_sp(v_layer) + strap_w / 2
        sx_hi = ix1 - rw_v / 2 - min_sp(v_layer) - strap_w / 2
        sy_lo = iy0 + rw_h / 2 + min_sp(h_layer) + strap_w / 2
        sy_hi = iy1 - rw_h / 2 - min_sp(h_layer) - strap_w / 2
        half = pitch * 0.5
        x = max(x0 + half, sx_lo)
        while x + half <= sx_hi + 1e-9:
            # Full core height so the boundary follow-pin rails are tapped too.
            add("VPWR", v_layer, x, miny, x, maxy, "strap", strap_w)
            add("VGND", v_layer, x + half, miny, x + half, maxy, "strap", strap_w)
            x += pitch
        y = max(y0 + half, sy_lo)
        while y + half <= sy_hi + 1e-9:
            add("VPWR", h_layer, ox0, y, ox1, y, "strap", strap_w)
            add("VGND", h_layer, ox0, y + half, ox1, y + half, "strap", strap_w)
            y += pitch

    # Light met1 follow-pin rails (row-aligned abstraction for IR / DRC)
    row_h = float(config.get("placement", {}).get("row_height_um", design.tech.get("site_height_um", 2.72)))
    y = miny
    row = 0
    while y <= maxy + 1e-9:
        net = rail_net(row)  # VGND at row-0 bottom; alternates with flipped rows
        add(net, follow_layer, minx, y, maxx, y, "follow_pin", follow_w)
        y += row_h
        row += 1

    grid = {
        "vdd_net": "VPWR",
        "vss_net": "VGND",
        "vdd_layer": vdd_layer,
        "vss_layer": vss_layer,
        "strap_pitch_um": pitch,
        "strap_layout": str(pcfg.get("strap_layout", "interleaved")),
        "width_ref_um": width_ref,
        "segments": segs,
    }
    design.power_grid = grid
    return grid
