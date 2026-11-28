"""Light detailed routing: pin access and on-track stubs to the global wires.

Each pin gets an *access point* on the routing grid (a met2 track crossing a
met1 track, inside the pin shape where possible). From there a stub climbs a
via stack and runs on tracks to the nearest point of the net's global wire:

* to a horizontal wire: one vertical met2 leg on the access track, then (only
  if the access track lies past the end of the wire) a jog along the wire's
  own track;
* to a vertical wire: a vertical met2 leg to a free horizontal track, a
  horizontal leg on that track, then a jog along the wire's track if needed.

Candidates (access point x target wire x horizontal track) are scored by
length plus a large penalty for every other-net shape they would touch, using
an occupancy index seeded with global wires, power, instance OBS and the stubs
placed so far. ``routing.pin_access: false`` falls back to the old L-shaped
off-grid stubs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pnr_tool.algorithms.pins import instance_pin_xy, pin_access_rect
from pnr_tool.design.object import DesignObject

BBox = Tuple[float, float, float, float]

_BUCKET = 2.0
_CONFLICT_COST = 1000.0
_MAX_ACCESS = 6
_MAX_TARGETS = 4


def add_pin_stubs(
    design: DesignObject,
    routing: Dict[str, List[dict]],
    config: Dict[str, Any],
    join_radius_um: float = 0.0,
) -> Dict[str, List[dict]]:
    """Connect every pin to its net's global wires.

    Global segments may carry a ``conn`` tag (one per routed piece of the
    net). After track assignment pieces no longer share an exact vertex at a
    pin, so the pin is stubbed to the nearest point of every piece that comes
    within ``join_radius_um``; the pin joins them.
    """
    rcfg = config.get("routing", {})
    if not rcfg.get("pin_stubs", True):
        return routing
    if not rcfg.get("pin_access", True):
        return _legacy_stubs(design, routing, rcfg, join_radius_um)

    tech = design.tech or {}
    occ = _Occupancy(tech)
    for net, segs in routing.items():
        for s in segs:
            occ.add_seg(net, s)
    for ps in (design.power_grid or {}).get("segments", []) or []:
        occ.add_seg(str(ps.get("net", "VPWR")), ps)
    for net_name, layer, bb in _obs_rects(design):
        occ.add_rect(net_name, layer, bb)

    out: Dict[str, List[dict]] = {}
    stats = {"pins": 0, "conflicts": 0, "on_grid": 0}
    local_nets = [
        net for net, ninfo in design.nets.items()
        if net not in routing and len(ninfo.get("pins", []) or []) >= 2
    ]
    for net in list(routing) + local_nets:
        segs = routing.get(net, [])
        ninfo = design.nets.get(net, {})
        pins = list(ninfo.get("pins", []))
        tagged = []
        for s in segs:
            ns = dict(s)
            ns.setdefault("role", "global")
            tagged.append(ns)
        if not any(_dir(s) is not None for s in tagged):
            # every pin sits in one gcell, so global routing drew nothing:
            # give the net a short local trunk for the stubs to land on
            trunk = _local_trunk(design, pins, tech)
            if trunk is None:
                out[net] = tagged
                continue
            tagged.append(trunk)
        wires = [s for s in tagged if _dir(s) is not None]
        groups: Dict[Any, List[dict]] = defaultdict(list)
        for s in wires:
            groups[s.get("conn", -1)].append(s)
        new_segs: List[dict] = []
        taps: List[Tuple[float, float]] = []
        for inst, pin in pins:
            access = _access_points(design, inst, pin)
            if not access:
                continue
            stats["pins"] += 1
            cx, cy = access[0][2], access[0][3]
            # targets: nearest wire overall, plus the nearest of every piece in reach
            ranked = sorted(wires, key=lambda s: _dist_to_seg(cx, cy, s))
            targets = ranked[:_MAX_TARGETS]
            if join_radius_um > 0 and len(groups) > 1:
                joins = []
                for gsegs in groups.values():
                    g = min(gsegs, key=lambda s: _dist_to_seg(cx, cy, s))
                    if _dist_to_seg(cx, cy, g) <= join_radius_um:
                        joins.append(g)
            else:
                joins = []
            if not targets:
                continue
            chosen_any = False
            # join pieces first (each must be reached), then make sure we hit one
            todo: List[List[dict]] = [[j] for j in joins] if joins else [targets]
            for cand_targets in todo:
                best = _best_stub(net, access, cand_targets, occ, tech)
                if best is None:
                    continue
                cost, legs, conflicts, tap, pads = best
                stats["conflicts"] += conflicts
                for leg in legs:
                    occ.add_seg(net, leg)
                for layer, bb in pads:
                    occ.add_rect(net, layer, bb)
                new_segs.extend(legs)
                taps.append(tap)
                chosen_any = True
            if chosen_any:
                stats["on_grid"] += 1
        out[net] = split_at_points(tagged, taps) + new_segs
    for net, segs in routing.items():
        out.setdefault(net, segs)
    design.meta["pin_access"] = stats
    return out


# --------------------------------------------------------------------- access


def _layer_info(tech: dict, layer: str) -> dict:
    return (tech.get("layers") or {}).get(layer, {}) or {}


def _tracks_near(tech: dict, layer: str, v: float, lo: float, hi: float, n: int) -> List[float]:
    info = _layer_info(tech, layer)
    p = float(info.get("pitch_um") or 0.46)
    off = float(info.get("offset_um") or p / 2)
    k0 = math.ceil((lo - off) / p - 1e-9)
    k1 = math.floor((hi - off) / p + 1e-9)
    inside = [round(off + k * p, 4) for k in range(k0, k1 + 1)]
    if not inside:
        k = round((v - off) / p)
        inside = [round(off + (k + d) * p, 4) for d in (0, -1, 1)]
    inside.sort(key=lambda t: abs(t - v))
    return inside[:n]


Access = Tuple[float, float, float, float, Optional[str], float]


def _access_points(design: DesignObject, inst: str, pin: str) -> List[Access]:
    """[(ax, ay, cx, cy, pin_layer, ix)] sorted best first.

    (cx, cy) is the pin centre, (ix, ay) a track crossing inside the pin shape
    and ax the met2 track the stub climbs on. When ax != ix a short met1 jog
    joins them, which lets the stub dodge a met2 track already taken over the
    pin.
    """
    c = instance_pin_xy(design, inst, pin)
    if c is None:
        return []
    cx, cy = c
    tech = design.tech or {}
    if inst.startswith("PORT:"):
        minx, _miny, maxx, _maxy = (float(v) for v in design.die_area)
        xs = _tracks_near(tech, "met2", cx, minx, maxx, 1)
        ax = xs[0] if xs else cx
        if abs(ax - cx) < 1e-9:
            return [(cx, cy, cx, cy, None, cx)]
        # side port: a met3 leg in from the die edge to the first met2 track
        return [(ax, cy, cx, cy, "met3", ax)]
    rect = pin_access_rect(design, inst, pin)
    if rect is None:
        xs = _tracks_near(tech, "met2", cx, cx, cx, 2)
        ys = _tracks_near(tech, "met1", cy, cy, cy, 2)
        layer = None
    else:
        layer, (x1, y1, x2, y2) = rect
        xs = _tracks_near(tech, "met2", cx, x1, x2, 3)
        ys = _tracks_near(tech, "met1", cy, y1, y2, 3)
    pts: List[Access] = [(ax, ay, cx, cy, layer, ax) for ax in xs for ay in ys]
    pts.sort(key=lambda p: abs(p[0] - cx) + abs(p[1] - cy))
    pts = pts[:_MAX_ACCESS]
    if pts and layer is not None:
        ix, iy = pts[0][0], pts[0][1]
        p2 = float(_layer_info(tech, "met2").get("pitch_um") or 0.46)
        for k in (1, -1, 2, -2, 3, -3):
            pts.append((round(ix + k * p2, 4), iy, cx, cy, layer, ix))
    return pts


def _local_trunk(design: DesignObject, pins: Sequence[Tuple[str, str]], tech: dict) -> Optional[dict]:
    """A met3 track wire spanning the pins' access columns (met2 if they share one)."""
    acc = [a[0] for a in (_access_points(design, i, p) for i, p in pins) if a]
    if len(acc) < 2:
        return None
    xs = [a[0] for a in acc]
    ys = [a[1] for a in acc]
    lo, hi = min(xs), max(xs)
    if hi - lo > 1e-6:
        my = sum(ys) / len(ys)
        ty = _tracks_near(tech, "met3", my, my, my, 1)[0]
        return {"layer": "met3", "x1": lo, "y1": ty, "x2": hi, "y2": ty, "role": "global", "conn": 0}
    ylo, yhi = min(ys), max(ys)
    if yhi - ylo < 1e-6:
        yhi = ylo + float(_layer_info(tech, "met2").get("pitch_um") or 0.46)
    return {"layer": "met2", "x1": lo, "y1": ylo, "x2": lo, "y2": yhi, "role": "global", "conn": 0}


def _pin_legs(acc: Access) -> List[dict]:
    """Wire on the pin layer from the in-pin access point to the pin centre,
    plus the met1 jog to the climb track when there is one."""
    ax, ay, cx, cy, layer, ix = acc
    if layer is None:
        return []
    legs = []
    if abs(ay - cy) > 1e-9:
        legs.append({"layer": layer, "x1": ix, "y1": ay, "x2": ix, "y2": cy, "role": "pin"})
    if abs(ix - cx) > 1e-9:
        legs.append({"layer": layer, "x1": ix, "y1": cy, "x2": cx, "y2": cy, "role": "pin"})
    if not legs:
        # access point is the pin centre: a minimal pad on the pin layer
        legs.append({"layer": layer, "x1": ix, "y1": ay, "x2": ix, "y2": ay + 0.17, "role": "pin"})
    if abs(ax - ix) > 1e-9:
        jl = "met1" if layer == "li1" else layer
        legs.append({"layer": jl, "x1": ix, "y1": ay, "x2": ax, "y2": ay, "role": "stub"})
    return legs


def _best_stub(
    net: str,
    access: Sequence[Access],
    targets: Sequence[dict],
    occ: "_Occupancy",
    tech: dict,
) -> Optional[tuple]:
    """(cost, segments, conflicts, tap point, via pads) of the cheapest stub."""
    best: Optional[tuple] = None
    vlayer = "met2"
    for acc in access:
        ax, ay, cx, cy, player, ix = acc
        base = _pin_legs(acc)
        base_len = sum(abs(l["x1"] - l["x2"]) + abs(l["y1"] - l["y2"]) for l in base if l["role"] == "stub")
        base_conf = sum(occ.conflicts(net, l) for l in base if l["role"] == "stub")
        for tgt in targets:
            for legs in _stub_candidates(ax, ay, tgt, vlayer, tech):
                length = base_len + sum(abs(l["x1"] - l["x2"]) + abs(l["y1"] - l["y2"]) for l in legs)
                tap = (float(legs[-1]["x2"]), float(legs[-1]["y2"])) if legs else (ax, ay)
                pads = _candidate_pads(base + legs, tap, tgt, tech)
                conflicts = base_conf + sum(occ.conflicts(net, l) for l in legs)
                conflicts += sum(occ.conflicts_rect(net, layer, bb) for layer, bb in pads)
                cost = length + _CONFLICT_COST * conflicts + 0.2 * (abs(ix - cx) + abs(ay - cy))
                if best is None or cost < best[0]:
                    best = (cost, base + legs, conflicts, tap, pads)
                if best[2] == 0 and cost < 1e-6:
                    return best
        if best is not None and best[2] == 0 and acc[0] == acc[5]:
            # a clean stub straight off the pin: don't bother with jogged access
            continue
    return best


def _stub_candidates(ax: float, ay: float, tgt: dict, vlayer: str, tech: dict) -> Iterable[List[dict]]:
    x1, y1, x2, y2 = float(tgt["x1"]), float(tgt["y1"]), float(tgt["x2"]), float(tgt["y2"])
    tl = str(tgt["layer"])
    if _dir(tgt):  # horizontal wire at y1
        yt = y1
        qx = min(max(ax, min(x1, x2)), max(x1, x2))
        legs = []
        if abs(ay - yt) > 1e-9:
            legs.append(_seg(vlayer, ax, ay, ax, yt))
        if abs(qx - ax) > 1e-9:
            legs.append(_seg(tl, ax, yt, qx, yt))
        yield legs
        return
    # vertical wire at x1
    xt = x1
    lo, hi = min(y1, y2), max(y1, y2)
    if abs(ax - xt) < 1e-9:
        qy = min(max(ay, lo), hi)
        yield [_seg(tl if abs(qy - ay) > 1e-9 else vlayer, ax, ay, ax, qy)]
        return
    hlayer = "met3" if tl in ("met2", "met4") else "met1"
    ylo, yhi = min(ay, lo), max(ay, hi)
    for yh in _tracks_near(tech, hlayer, min(max(ay, lo), hi), ylo, yhi, 4):
        legs = []
        if abs(yh - ay) > 1e-9:
            legs.append(_seg(vlayer, ax, ay, ax, yh))
        legs.append(_seg(hlayer, ax, yh, xt, yh))
        qy = min(max(yh, lo), hi)
        if abs(qy - yh) > 1e-9:
            legs.append(_seg(tl, xt, yh, xt, qy))
        yield legs


_STACK = ("li1", "met1", "met2", "met3", "met4", "met5")


def _pad_half(tech: dict, a: str, b: str, layer: str) -> float:
    ia, ib = _layer_info(tech, a), _layer_info(tech, b)
    cut = min(
        float(ia.get("via_size_um") or tech.get("via_size_um") or 0.15),
        float(ib.get("via_size_um") or tech.get("via_size_um") or 0.15),
        float(tech.get("via_size_um") or 0.15),
    )
    wl = [float(i.get("width_um") or 0) for i in (ia, ib) if i.get("width_um")]
    if wl:
        cut = min(cut, min(wl))
    li = _layer_info(tech, layer)
    enc = float(li.get("enclosure_um") or tech.get("enclosure_um") or 0.055)
    return max(cut * 0.5 + enc, float(li.get("width_um") or 0.0) * 0.5)


def _stack_pads(tech: dict, x: float, y: float, layers: Iterable[str]) -> List[Tuple[str, BBox]]:
    """Landing pads of the via stack joining ``layers`` at (x, y), as DRC draws them."""
    idx = sorted({_STACK.index(l) for l in layers if l in _STACK})
    if len(idx) < 2:
        return []
    out: List[Tuple[str, BBox]] = []
    for i in range(idx[0], idx[-1]):
        a, b = _STACK[i], _STACK[i + 1]
        for layer in (a, b):
            h = _pad_half(tech, a, b, layer)
            out.append((layer, (x - h, y - h, x + h, y + h)))
    return out


def _candidate_pads(
    segs: List[dict], tap: Tuple[float, float], tgt: dict, tech: dict
) -> List[Tuple[str, BBox]]:
    """Via pads DRC will draw for this stub: every point where its segments
    (and the target wire, at the tap) meet on different layers."""
    at: Dict[Tuple[float, float], set] = defaultdict(set)
    for l in segs:
        at[(round(float(l["x1"]), 6), round(float(l["y1"]), 6))].add(l["layer"])
        at[(round(float(l["x2"]), 6), round(float(l["y2"]), 6))].add(l["layer"])
    at[(round(tap[0], 6), round(tap[1], 6))].add(str(tgt["layer"]))
    pads: List[Tuple[str, BBox]] = []
    for (x, y), layers in at.items():
        pads.extend(_stack_pads(tech, x, y, layers))
    return pads


def _seg(layer: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    return {"layer": layer, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "role": "stub"}


def _dir(s: dict) -> Optional[bool]:
    dx = abs(float(s["x1"]) - float(s["x2"]))
    dy = abs(float(s["y1"]) - float(s["y2"]))
    if dy < 1e-9 and dx > 1e-9:
        return True
    if dx < 1e-9 and dy > 1e-9:
        return False
    return None


def _dist_to_seg(x: float, y: float, s: dict) -> float:
    x1, y1, x2, y2 = float(s["x1"]), float(s["y1"]), float(s["x2"]), float(s["y2"])
    qx = min(max(x, min(x1, x2)), max(x1, x2))
    qy = min(max(y, min(y1, y2)), max(y1, y2))
    return abs(x - qx) + abs(y - qy)


def _obs_rects(design: DesignObject) -> List[Tuple[str, str, BBox]]:
    from pnr_tool.checkers.drc import _instance_obs_rects

    return [(r.net, r.layer, r.bbox) for r in _instance_obs_rects(design) if r.layer.startswith("met")]


def split_at_points(segs: List[dict], points: Sequence[Tuple[float, float]]) -> List[dict]:
    """Split straight segments wherever a tap point lies strictly inside them.

    A tap from another layer then lands on a segment end, where via inference
    puts a real via.
    """
    if not points:
        return segs
    out: List[dict] = []
    for s in segs:
        d = _dir(s)
        if d is None:
            out.append(s)
            continue
        x1, y1, x2, y2 = float(s["x1"]), float(s["y1"]), float(s["x2"]), float(s["y2"])
        if d:
            lo, hi = min(x1, x2), max(x1, x2)
            cuts = sorted({px for px, py in points if abs(py - y1) < 1e-9 and lo + 1e-9 < px < hi - 1e-9})
            if not cuts:
                out.append(s)
                continue
            xs = [lo] + cuts + [hi]
            for a, b in zip(xs, xs[1:]):
                ns = dict(s)
                ns.update(x1=a, y1=y1, x2=b, y2=y1)
                out.append(ns)
        else:
            lo, hi = min(y1, y2), max(y1, y2)
            cuts = sorted({py for px, py in points if abs(px - x1) < 1e-9 and lo + 1e-9 < py < hi - 1e-9})
            if not cuts:
                out.append(s)
                continue
            ys = [lo] + cuts + [hi]
            for a, b in zip(ys, ys[1:]):
                ns = dict(s)
                ns.update(x1=x1, y1=a, x2=x1, y2=b)
                out.append(ns)
    return out


# ------------------------------------------------------------------ occupancy


class _Occupancy:
    """Bucketed metal shapes per layer, for "does this leg touch another net?"."""

    def __init__(self, tech: dict) -> None:
        self.tech = tech
        self.rects: Dict[Tuple[str, int, int], List[Tuple[BBox, str]]] = defaultdict(list)

    def _width(self, layer: str, seg: dict) -> float:
        w = seg.get("width_um") or seg.get("width")
        if w:
            return float(w)
        return float(_layer_info(self.tech, layer).get("width_um") or 0.14)

    def _space(self, layer: str) -> float:
        return float(_layer_info(self.tech, layer).get("min_spacing_um") or 0.14)

    def _bbox(self, seg: dict) -> Tuple[str, BBox]:
        layer = str(seg.get("layer", "met2"))
        hw = self._width(layer, seg) / 2
        x1, x2 = sorted((float(seg["x1"]), float(seg["x2"])))
        y1, y2 = sorted((float(seg["y1"]), float(seg["y2"])))
        return layer, (x1 - hw, y1 - hw, x2 + hw, y2 + hw)

    def add_seg(self, net: str, seg: dict) -> None:
        layer, bb = self._bbox(seg)
        self.add_rect(net, layer, bb)

    def add_rect(self, net: str, layer: str, bb: BBox) -> None:
        for key in self._keys(layer, bb):
            self.rects[key].append((bb, net))

    @staticmethod
    def _keys(layer: str, bb: BBox) -> Iterable[Tuple[str, int, int]]:
        for i in range(int(math.floor(bb[0] / _BUCKET)), int(math.floor(bb[2] / _BUCKET)) + 1):
            for j in range(int(math.floor(bb[1] / _BUCKET)), int(math.floor(bb[3] / _BUCKET)) + 1):
                yield (layer, i, j)

    def conflicts(self, net: str, seg: dict) -> int:
        layer, bb = self._bbox(seg)
        return self.conflicts_rect(net, layer, bb)

    def conflicts_rect(self, net: str, layer: str, bb: BBox) -> int:
        sp = self._space(layer) - 1e-6
        g = (bb[0] - sp, bb[1] - sp, bb[2] + sp, bb[3] + sp)
        seen = set()
        n = 0
        for key in self._keys(layer, g):
            for other, onet in self.rects.get(key, ()):
                if onet == net:
                    continue
                if other[0] < g[2] and g[0] < other[2] and other[1] < g[3] and g[1] < other[3]:
                    k = (other, onet)
                    if k not in seen:
                        seen.add(k)
                        n += 1
        return n


# --------------------------------------------------------------------- legacy


def _legacy_stubs(
    design: DesignObject,
    routing: Dict[str, List[dict]],
    rcfg: Dict[str, Any],
    join_radius_um: float,
) -> Dict[str, List[dict]]:
    """Pre-pin-access behaviour: off-grid L stubs on the first segment's layer."""
    default_layer = str(rcfg.get("default_layer", "met2"))
    out: Dict[str, List[dict]] = {}
    for net, segs in routing.items():
        ninfo = design.nets.get(net, {})
        pins = list(ninfo.get("pins", []))
        if not segs:
            out[net] = list(segs)
            continue
        tagged = []
        for s in segs:
            ns = dict(s)
            ns.setdefault("role", "global")
            tagged.append(ns)
        points = _path_points(tagged)
        groups: Dict[Any, List[Tuple[float, float]]] = {}
        if join_radius_um > 0:
            for sg in tagged:
                if "conn" in sg:
                    groups.setdefault(sg["conn"], []).extend(_path_points([sg]))
        for inst, pin in pins:
            xy = instance_pin_xy(design, inst, pin)
            if xy is None:
                continue
            px, py = xy
            nearest = _nearest_point(px, py, points)
            if nearest is None:
                continue
            targets = [nearest]
            for gpts in groups.values():
                gp = _nearest_point(px, py, gpts)
                if gp is None or gp == nearest:
                    continue
                if abs(px - gp[0]) + abs(py - gp[1]) <= join_radius_um:
                    targets.append(gp)
            layer = str(tagged[0].get("layer", default_layer))
            for nx, ny in dict.fromkeys(targets):
                _append_stub(tagged, layer, px, py, nx, ny)
        out[net] = tagged
    return out


def _append_stub(tagged: List[dict], layer: str, px: float, py: float, nx: float, ny: float) -> None:
    """L-shaped stub from the pin (px, py) to the path vertex (nx, ny)."""
    if abs(px - nx) + abs(py - ny) < 1e-6:
        return
    if abs(px - nx) > 1e-9:
        tagged.append({"layer": layer, "x1": px, "y1": py, "x2": nx, "y2": py, "role": "stub"})
    if abs(py - ny) > 1e-9:
        tagged.append({"layer": layer, "x1": nx, "y1": py, "x2": nx, "y2": ny, "role": "stub"})


def _path_points(segs: List[dict]) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for s in segs:
        try:
            pts.append((float(s["x1"]), float(s["y1"])))
            pts.append((float(s["x2"]), float(s["y2"])))
        except (KeyError, TypeError, ValueError):
            continue
    return pts


def _nearest_point(
    x: float, y: float, points: List[Tuple[float, float]]
) -> Optional[Tuple[float, float]]:
    if not points:
        return None
    return min(points, key=lambda p: abs(p[0] - x) + abs(p[1] - y))
