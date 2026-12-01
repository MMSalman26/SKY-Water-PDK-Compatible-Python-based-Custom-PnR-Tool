"""Die sizing (init_fp) and boundary I/O pad placement (ioplacer)."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from pnr_tool.design.object import DesignObject

DieArea = Tuple[float, float, float, float]

# Default placeholder until floorplan runs.
_DEFAULT_DIE: DieArea = (0.0, 0.0, 100.0, 100.0)


def die_is_placeholder(die: DieArea) -> bool:
    return tuple(float(v) for v in die) == _DEFAULT_DIE


def estimate_die_area(design: DesignObject, config: Dict[str, Any]) -> DieArea:
    """OpenLane ``init_fp`` analogue: size the die from cell area / utilization.

    * ``placement.die_utilization``: standard-cell area / die area. Well taps
      (one per ``tap.pitch_um`` per row) are counted in, since they are
      inserted after placement and take row space too.
    * ``placement.aspect_ratio``: height / width (1.0 = square).
    * The width is a whole number of sites and the height a whole number of
      rows, on the manufacturing grid, so rows, sites and the routing grid
      line up from the die origin.
    * The die is never smaller than the power rings plus a few rows.

    Sets ``design.die_area`` and returns it. Safe to call before placement.
    """
    place_cfg = config.get("placement", {})
    util = float(place_cfg.get("die_utilization", 0.6))
    aspect = float(place_cfg.get("aspect_ratio", 1.0) or 1.0)
    row_h = float(place_cfg.get("row_height_um", design.tech.get("site_height_um", 2.72)))
    site = float((design.tech or {}).get("site_width_um", 0.46) or 0.46)
    spacing = float(place_cfg.get("cell_spacing_um", 0.0))

    lib_cells = design.library.get("cells", {})
    total_area = 0.0
    max_w = 0.0
    max_h = row_h
    for info in design.cells.values():
        lib = lib_cells.get(info.get("cell_type", ""), {})
        w = float(lib.get("width", 1.38))
        h = float(lib.get("height", row_h))
        total_area += w * h
        max_w = max(max_w, w)
        max_h = max(max_h, h)

    if total_area <= 0:
        total_area = 100.0
    row_h = max(row_h, max_h)
    util = min(max(util, 0.05), 0.95)
    aspect = min(max(aspect, 0.2), 5.0)

    # Taps: one tap per tap pitch per row; solve area = cells + taps for the die.
    tap_cfg = config.get("tap", {}) or {}
    tap_frac = 0.0
    if tap_cfg.get("enable", True):
        tap_w = float(lib_cells.get(str(tap_cfg.get("cell", "")), {}).get("width", site))
        tap_frac = tap_w / max(float(tap_cfg.get("pitch_um", 15.0)), 1.0)
    area = total_area / util / max(1.0 - tap_frac / util, 0.5)

    # Smallest die that still holds both power rings and a few rows of core.
    pcfg = config.get("power", {}) or {}
    ring_extent = float(pcfg.get("ring_inset_um", 1.0)) + 2 * float(pcfg.get("ring_width_um", 1.6)) + 2.0
    min_side = 2 * ring_extent + 4 * row_h

    die_w = max(math.sqrt(area / aspect), max_w + 2 * spacing, min_side)
    rows = max(1, int(math.ceil(max(area / die_w, min_side) / row_h)))
    die_h = rows * row_h
    die_w = max(die_w, area / die_h)
    die_w = math.ceil(die_w / site - 1e-6) * site
    die_w = round(die_w, 3)
    die_h = round(die_h, 3)
    die: DieArea = (0.0, 0.0, float(die_w), float(die_h))
    design.die_area = die
    design.meta["floorplan"] = {
        "utilization": util,
        "aspect_ratio": aspect,
        "row_height_um": row_h,
        "site_width_um": site,
        "total_cell_area_um2": round(total_area, 3),
        "num_rows": rows,
        "sites_per_row": int(round(die_w / site)),
        "achieved_utilization": round(total_area / (die_w * die_h), 4),
    }
    return die


_CLOCK_NAMES = ("clk", "clock", "clk_i", "clock_i", "wb_clk_i", "hclk", "pclk", "aclk")


def _is_clock_port(name: str) -> bool:
    n = name.lower()
    return n in _CLOCK_NAMES or n.startswith("clk") or n.endswith("_clk") or n.endswith("clk_i")


def assign_port_positions(
    design: DesignObject,
    cell_xy: "Dict[str, Tuple[float, float]] | None" = None,
) -> Dict[str, Tuple[float, float]]:
    """Place primary ports on the die boundary (ioplacer analogue).

    Without ``cell_xy`` (before placement) ports are spread evenly: inputs on
    the left and bottom edges, outputs on the right and top, clock ports at
    the middle of the left edge (so the clock tree's root wire is short).

    With ``cell_xy`` (cell centres from global placement) every port moves to
    the boundary point nearest the centroid of the cells it connects to, and
    ports that land too close together are spread along their edge. The
    result is stored as edge + fraction, so later calls (die resize, CTS) keep
    it.
    """
    minx, miny, maxx, maxy = (float(v) for v in design.die_area)
    width = max(maxx - minx, 1e-6)
    height = max(maxy - miny, 1e-6)
    layers = (design.tech or {}).get("layers") or {}

    if cell_xy is not None:
        design.meta["port_sides"] = _placement_driven_sides(design, cell_xy)

    sides = design.meta.get("port_sides")
    if sides:
        positions = {}
        for name, (edge, t) in sides.items():
            if name not in design.ports:
                continue
            if edge == "L":
                positions[name] = (minx, miny + t * height)
            elif edge == "R":
                positions[name] = (maxx, miny + t * height)
            elif edge == "B":
                positions[name] = (minx + t * width, miny)
            else:
                positions[name] = (minx + t * width, maxy)
        missing = sorted(n for n in design.ports if n not in positions)
        positions.update(_walk_edges(missing, (minx, miny), (minx, maxy), (maxx, miny)))
    else:
        clocks = sorted(n for n, p in design.ports.items() if p.get("direction") == "input" and _is_clock_port(n))
        inputs = sorted(n for n, p in design.ports.items() if p.get("direction") == "input" and n not in clocks)
        outputs = sorted(n for n, p in design.ports.items() if p.get("direction") != "input")
        positions = {}
        positions.update(_walk_edges(inputs, (minx, miny), (minx, maxy), (maxx, miny)))
        positions.update(_walk_edges(outputs, (maxx, maxy), (maxx, miny), (minx, maxy)))
        for i, name in enumerate(clocks):
            t = 0.5 + (i - (len(clocks) - 1) / 2) * 0.02
            positions[name] = (minx, miny + t * height)

    # Put each pin on the routing grid of the layer that leaves its edge:
    # met2 tracks on the bottom/top edges, met3 tracks on the left/right.
    def _snap(v: float, layer: str, lo: float, hi: float) -> float:
        info = layers.get(layer) or {}
        p = float(info.get("pitch_um") or 0.0)
        if p <= 0:
            return v
        off = float(info.get("offset_um") or p / 2)
        k = round((v - lo - off) / p)
        t = lo + off + k * p
        if t > hi:
            t -= p
        if t < lo:
            t += p
        return round(t, 4)

    used: set = set()
    for name, (x, y) in sorted(positions.items()):
        if abs(x - minx) < 1e-9 or abs(x - maxx) < 1e-9:
            ny = _snap(y, "met3", miny, maxy)
            while (x, ny) in used and layers.get("met3"):
                ny = round(ny + float(layers["met3"].get("pitch_um")), 4)
            positions[name] = (x, ny)
        else:
            nx = _snap(x, "met2", minx, maxx)
            while (nx, y) in used and layers.get("met2"):
                nx = round(nx + float(layers["met2"].get("pitch_um")), 4)
            positions[name] = (nx, y)
        used.add(positions[name])

    for name, (x, y) in positions.items():
        info = design.ports.setdefault(name, {"direction": "inout"})
        info["x"] = min(max(x, minx), maxx)
        info["y"] = min(max(y, miny), maxy)
    design.meta["port_positions"] = {k: tuple(v) for k, v in positions.items()}
    return positions


def _placement_driven_sides(
    design: DesignObject, cell_xy: Dict[str, Tuple[float, float]]
) -> Dict[str, Tuple[str, float]]:
    """Edge and position (fraction along the edge) for each port, from placement."""
    minx, miny, maxx, maxy = (float(v) for v in design.die_area)
    width = max(maxx - minx, 1e-6)
    height = max(maxy - miny, 1e-6)
    layers = (design.tech or {}).get("layers") or {}
    # minimum spacing between pins on an edge: two routing pitches
    gap_v = 2 * float((layers.get("met3") or {}).get("pitch_um") or 0.68)
    gap_h = 2 * float((layers.get("met2") or {}).get("pitch_um") or 0.46)

    conn: Dict[str, List[Tuple[float, float]]] = {n: [] for n in design.ports}
    for net, ninfo in design.nets.items():
        pins = ninfo.get("pins", [])
        ports = [str(i).split(":", 1)[1] for i, _p in pins if str(i).startswith("PORT:")]
        if not ports:
            continue
        pts = [cell_xy[i] for i, _p in pins if i in cell_xy]
        if len(pts) > 64:  # very wide nets (resets) say nothing about direction
            pts = []
        for p in ports:
            if p in conn:
                conn[p].extend(pts)

    want: Dict[str, Tuple[str, float]] = {}
    cx0, cy0 = minx + width / 2, miny + height / 2
    for name, pts in conn.items():
        if pts:
            x = sum(p[0] for p in pts) / len(pts)
            y = sum(p[1] for p in pts) / len(pts)
        elif _is_clock_port(name):
            x, y = minx, cy0
        else:
            x, y = cx0, cy0
        d = {"L": x - minx, "R": maxx - x, "B": y - miny, "T": maxy - y}
        if _is_clock_port(name) and not pts:
            edge = "L"
        else:
            edge = min(d, key=lambda k: (d[k], k))
        t = (y - miny) / height if edge in ("L", "R") else (x - minx) / width
        want[name] = (edge, min(max(t, 0.0), 1.0))

    out: Dict[str, Tuple[str, float]] = {}
    for edge in ("L", "R", "B", "T"):
        names = sorted((n for n, (e, _t) in want.items() if e == edge), key=lambda n: (want[n][1], n))
        if not names:
            continue
        length = height if edge in ("L", "R") else width
        gap = (gap_v if edge in ("L", "R") else gap_h) / length
        if gap * (len(names) + 1) > 1.0:
            gap = 1.0 / (len(names) + 1)
        ts = [want[n][1] for n in names]
        # forward pass keeps order and spacing, backward pass pulls back from the end
        for i in range(len(ts)):
            lo = gap / 2 if i == 0 else ts[i - 1] + gap
            ts[i] = max(ts[i], lo)
        for i in range(len(ts) - 1, -1, -1):
            hi = 1.0 - gap / 2 if i == len(ts) - 1 else ts[i + 1] - gap
            ts[i] = min(ts[i], hi)
        for n, t in zip(names, ts):
            out[n] = (edge, t)
    return out


def _walk_edges(
    names: list[str],
    corner: Tuple[float, float],
    vertical_far: Tuple[float, float],
    horizontal_far: Tuple[float, float],
) -> Dict[str, Tuple[float, float]]:
    """Distribute ``names`` along the vertical edge first, then the horizontal one."""
    if not names:
        return {}
    cx, cy = corner
    vy = vertical_far[1]
    hx = horizontal_far[0]
    half = (len(names) + 1) // 2
    out: Dict[str, Tuple[float, float]] = {}
    for i, name in enumerate(names[:half]):
        t = (i + 0.5) / half
        out[name] = (cx, cy + (vy - cy) * t)
    rest = names[half:]
    for i, name in enumerate(rest):
        t = (i + 0.5) / max(len(rest), 1)
        out[name] = (cx + (hx - cx) * t, cy)
    return out
