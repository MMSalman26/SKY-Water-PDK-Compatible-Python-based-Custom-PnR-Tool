"""Track-grid detailed router (TritonRoute-inspired).

Replaces "global wires as final geometry" with real detailed routing:

1. **Routing grid.** One node per track crossing on every routing layer.
   The base grid is the met2 track pitch in x (0.46 um) and the met1 track
   pitch in y (0.34 um). Upper layers use every k-th base track, where k is
   their pitch over the base pitch (met3 0.68 = 2 x 0.34, met4 0.92 = 2 x 0.46),
   so every via lands exactly on tracks of both layers. Wires run only in a
   layer's preferred direction; vias join the same (x, y) on adjacent layers.
2. **Design rules from the tech data.** Wire widths, via cut sizes and
   enclosures, pad sizes and spacings are computed with the same formulas the
   DRC checker uses. From them each layer gets its line-end exclusion (how
   many nodes along a track must separate two nets) and its via-to-via
   exclusion on neighbouring tracks.
3. **Blockages.** Power rings, straps and follow-pin rails, cell OBS and
   pins of other nets block every node whose wire or via pad would come
   within spacing of them. Pin metal is reserved for its own net.
4. **Pin access.** Each pin gets up to a few access points: grid nodes
   inside the pin shape whose via pads clear every other net's li1/met1
   shape and the cell's own internal contacts. Narrow pins with no grid
   crossing get an off-grid access with a short met1 stub.
5. **Search and repair.** Nets are routed shortest first with A*
   (multi-source from the net's partial tree, multi-target to the next pin's
   access points). Then negotiated-congestion rip-up and reroute
   (PathFinder: present-congestion cost that rises every round, plus a
   history cost on nodes that stayed in conflict) runs until no two nets
   share a node or violate a spacing rule.

The hot loop runs in C++ (``pnr_tool._pnr_droute``); :class:`_PyKernel` is a
line-for-line pure-Python mirror with the same tie-breaking, used when the
extension is not built or ``PNR_NO_NATIVE=1``.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from pnr_tool.algorithms.base import RoutingAlgorithm
from pnr_tool.algorithms.floorplan import assign_port_positions
from pnr_tool.algorithms.rows import mirror_local
from pnr_tool.design.object import DesignObject

BBox = Tuple[float, float, float, float]

F_WIRE_HARD = 1
F_VIA_HARD = 2
F_WIRE_RESV = 4
F_VIA_RESV = 8
F_SOFT_RESV = 16

_SAFETY = 1e-4  # um of slack on every spacing test (float noise in the checker)

DEFAULTS: Dict[str, Any] = {
    "layers": ["met1", "met2", "met3", "met4", "met5"],
    "cost_factor": {"met1": 1.3},
    "wrong_way": {"met1": 4.0},
    "via_cost": 1.5,
    "pen_unit": 4.0,
    "pin_pen": 6.0,
    "hist_inc": 1.0,
    "pres0": 2.0,
    "pres_mult": 1.3,
    "max_iters": 80,
    "margin0_um": 4.0,
    "margin1_um": 20.0,
    "max_access": 6,
    "patience": 15,
    # final DRC repair (repair_drc): passes, net orders tried per cluster,
    # window margin, radius of neighbouring wires ripped up on a retry
    "repair_passes": 5,
    "repair_orders": 6,
    "repair_margin_um": 3.0,
    "repair_neighbour_um": 2.0,
}


# ---------------------------------------------------------------------------
# Tech helpers (same formulas as pnr_tool.checkers.drc)
# ---------------------------------------------------------------------------

def _linfo(tech: dict, layer: str) -> dict:
    return (tech.get("layers") or {}).get(layer) or {}


def _width(tech: dict, layer: str) -> float:
    return float(_linfo(tech, layer).get("width_um") or 0.0)


def _spacing(tech: dict, layer: str) -> float:
    info = _linfo(tech, layer)
    return float(info.get("min_spacing_um") or float(info.get("pitch_um") or 0.46) * 0.5)


def _cut_size(tech: dict, la: str, lb: str) -> float:
    """Cut edge length ``drc._infer_vias`` draws between ``la`` and ``lb``."""
    default_sz = float(tech.get("via_size_um") or 0.15)

    def vs(l: str) -> float:
        return float(_linfo(tech, l).get("via_size_um") or tech.get("via_size_um") or 0.15)

    sz = min(vs(la), vs(lb), default_sz)
    w_lim = min(_width(tech, la) or sz, _width(tech, lb) or sz)
    if w_lim > 0:
        sz = min(sz, w_lim)
    return sz


def _pad_half(tech: dict, layer: str, cut: float) -> float:
    """Half size of the landing pad ``drc._via_pads`` puts on ``layer``."""
    enc = float(_linfo(tech, layer).get("enclosure_um") or tech.get("enclosure_um") or 0.055)
    return max(cut * 0.5 + enc, _width(tech, layer) * 0.5)


def _edge_gap(a: BBox, b: BBox) -> float:
    ox = min(a[2], b[2]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    if ox > 0 and oy > 0:
        return -min(ox, oy)
    if ox > 0:
        return max(a[1], b[1]) - min(a[3], b[3])
    if oy > 0:
        return max(a[0], b[0]) - min(a[2], b[2])
    dx = max(a[0], b[0]) - min(a[2], b[2])
    dy = max(a[1], b[1]) - min(a[3], b[3])
    return (dx * dx + dy * dy) ** 0.5


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

class _LayerSpec:
    __slots__ = (
        "name", "idx", "dir", "tstride", "astride", "si", "sj", "ni", "nj", "off",
        "step", "cross", "width", "sp", "pad", "ext", "cf", "excl", "via_cross",
    )


class RouteGrid:
    """Node geometry and per-layer rules."""

    def __init__(self, design: DesignObject, dcfg: Dict[str, Any]) -> None:
        tech = design.tech or {}
        self.tech = tech
        names = [str(n) for n in dcfg.get("layers", DEFAULTS["layers"]) if _linfo(tech, str(n))]
        if len(names) < 2:
            raise ValueError("detailed router needs at least two routing layers")
        dirs = [0 if _linfo(tech, n).get("direction", "horizontal") == "horizontal" else 1 for n in names]
        first_h = next((n for n, d in zip(names, dirs) if d == 0), None)
        first_v = next((n for n, d in zip(names, dirs) if d == 1), None)
        if first_h is None or first_v is None:
            raise ValueError("detailed router needs a horizontal and a vertical layer")
        minx, miny, maxx, maxy = (float(v) for v in design.die_area)
        self.die = (minx, miny, maxx, maxy)
        vinfo, hinfo = _linfo(tech, first_v), _linfo(tech, first_h)
        self.dx = float(vinfo.get("pitch_um") or 0.46)
        self.dy = float(hinfo.get("pitch_um") or 0.34)
        self.x0 = minx + float(vinfo.get("offset_um", self.dx / 2.0))
        self.y0 = miny + float(hinfo.get("offset_um", self.dy / 2.0))
        self.nx = max(1, int(math.floor((maxx - self.dx * 0.5 - self.x0) / self.dx + 1e-9)) + 1)
        self.ny = max(1, int(math.floor((maxy - self.dy * 0.5 - self.y0) / self.dy + 1e-9)) + 1)

        cfs = dict(DEFAULTS["cost_factor"])
        cfs.update(dcfg.get("cost_factor") or {})
        specs: List[_LayerSpec] = []
        for k, (name, d) in enumerate(zip(names, dirs)):
            s = _LayerSpec()
            s.name, s.idx, s.dir = name, k, d
            pitch = float(_linfo(tech, name).get("pitch_um") or (self.dy if d == 0 else self.dx))
            base = self.dy if d == 0 else self.dx
            s.tstride = max(1, int(round(pitch / base)))
            specs.append(s)
        for k, s in enumerate(specs):
            nb = [specs[q].tstride for q in (k - 1, k + 1) if 0 <= q < len(specs) and specs[q].dir != s.dir]
            s.astride = min(nb) if nb else 1
            if s.dir == 0:
                s.si, s.sj = s.astride, s.tstride
            else:
                s.si, s.sj = s.tstride, s.astride
            s.ni = (self.nx - 1) // s.si + 1
            s.nj = (self.ny - 1) // s.sj + 1
            s.step = s.si * self.dx if s.dir == 0 else s.sj * self.dy
            s.cross = s.sj * self.dy if s.dir == 0 else s.si * self.dx
            s.width = _width(tech, s.name)
            s.sp = _spacing(tech, s.name)
            s.cf = float(cfs.get(s.name, 1.0))
        off = 0
        for s in specs:
            s.off = off
            off += s.ni * s.nj
        self.N = off
        self.layers = specs
        self.by_name = {s.name: s for s in specs}
        # cut sizes between adjacent layers (+ li1 -> first layer for pin access)
        self.cuts: Dict[Tuple[str, str], float] = {}
        for a, b in zip(names, names[1:]):
            self.cuts[(a, b)] = _cut_size(tech, a, b)
        self.access_cut = _cut_size(tech, "li1", names[0])
        self.li1_pad = _pad_half(tech, "li1", self.access_cut)
        for k, s in enumerate(specs):
            pads = [s.width * 0.5]
            if k > 0:
                pads.append(_pad_half(tech, s.name, self.cuts[(names[k - 1], s.name)]))
            if k + 1 < len(specs):
                pads.append(_pad_half(tech, s.name, self.cuts[(s.name, names[k + 1])]))
            if k == 0:
                pads.append(_pad_half(tech, s.name, self.access_cut))
            s.pad = max(pads)
            s.ext = max(s.pad, s.width * 0.5)
            self._derive_rules(s)

    def _derive_rules(self, s: _LayerSpec) -> None:
        # line-end exclusion along the track: nearest legal distance between
        # two nets' ends (each a via pad) is 2*ext + spacing
        k = 1
        while k * s.step - 2.0 * s.ext < s.sp + _SAFETY:
            k += 1
        s.excl = k - 1
        # wire on the neighbouring track must always be legal (track pitch rule)
        if s.cross - s.width < s.sp + _SAFETY:
            raise ValueError(f"{s.name}: track pitch {s.cross} too small for width+spacing")
        p = s.pad
        if s.cross - p - s.width * 0.5 < s.sp + _SAFETY:
            # a pad would touch the wire on the next track: model it as a
            # via-to-via conflict on that track (conservative)
            pass
        vc: List[Tuple[int, int]] = []
        pad = (-p, -p, p, p)
        for dc in (-2, -1, 1, 2):
            for da in range(-3, 4):
                ax, ay = (da * s.step, dc * s.cross) if s.dir == 0 else (dc * s.cross, da * s.step)
                other = (ax - p, ay - p, ax + p, ay + p)
                if _edge_gap(pad, other) < s.sp + _SAFETY:
                    vc.append((da, dc))
        s.via_cross = vc

    # -- coordinates --
    def node(self, s: _LayerSpec, i: int, j: int) -> int:
        return s.off + (j // s.sj) * s.ni + (i // s.si)

    def node_xy(self, g: int) -> Tuple[_LayerSpec, int, int, float, float]:
        s = self.layer_of(g)
        k = g - s.off
        i = (k % s.ni) * s.si
        j = (k // s.ni) * s.sj
        return s, i, j, self.x0 + i * self.dx, self.y0 + j * self.dy

    def layer_of(self, g: int) -> _LayerSpec:
        for s in reversed(self.layers):
            if g >= s.off:
                return s
        return self.layers[0]

    def xs(self, s: _LayerSpec) -> np.ndarray:
        return self.x0 + np.arange(s.ni) * s.si * self.dx

    def ys(self, s: _LayerSpec) -> np.ndarray:
        return self.y0 + np.arange(s.nj) * s.sj * self.dy

    def kernel_layers(self) -> list:
        return [(s.dir, s.tstride, s.astride, s.cf, s.excl, list(s.via_cross)) for s in self.layers]


# ---------------------------------------------------------------------------
# Blockages
# ---------------------------------------------------------------------------

class _Blocker:
    def __init__(self, grid: RouteGrid) -> None:
        self.g = grid
        self.flags = np.zeros(grid.N, dtype=np.uint8)
        self.resv = np.full(grid.N, -1, dtype=np.int32)
        self._xs = {s.name: grid.xs(s) for s in grid.layers}
        self._ys = {s.name: grid.ys(s) for s in grid.layers}
        self._xl = {k: v.tolist() for k, v in self._xs.items()}
        self._yl = {k: v.tolist() for k, v in self._ys.items()}

    def view(self, arr: np.ndarray, s: _LayerSpec) -> np.ndarray:
        return arr[s.off : s.off + s.ni * s.nj].reshape(s.nj, s.ni)

    @staticmethod
    def _range(coords: List[float], lo: float, hi: float) -> Tuple[int, int]:
        """Same as searchsorted(lo, 'right'), searchsorted(hi, 'left') on the
        uniform track coordinates, without numpy call overhead."""
        n = len(coords)
        if n == 0:
            return 0, 0
        c0 = coords[0]
        p = (coords[-1] - c0) / (n - 1) if n > 1 else 1.0
        a = min(max(int((lo - c0) // p) + 1, 0), n)
        while a > 0 and coords[a - 1] > lo:
            a -= 1
        while a < n and coords[a] <= lo:
            a += 1
        b = min(max(int(math.ceil((hi - c0) / p)), 0), n)
        while b > 0 and coords[b - 1] >= hi:
            b -= 1
        while b < n and coords[b] < hi:
            b += 1
        return a, b

    def block(self, layer: str, bb: BBox, net: int = -1, spacing: Optional[float] = None) -> None:
        """Block nodes near ``bb``; ``net >= 0`` reserves them for that net instead."""
        s = self.g.by_name.get(layer)
        if s is None:
            return
        sp = s.sp if spacing is None else spacing
        sp = sp - _SAFETY if sp > 0 else 0.0
        xs, ys = self._xl[layer], self._yl[layer]
        fl = self.view(self.flags, s)
        rv = self.view(self.resv, s)
        hw = s.width * 0.5
        # wire: across +-w/2, along +-ext ; via pad: +-pad both ways
        if s.dir == 0:
            wx, wy = s.ext, hw
        else:
            wx, wy = hw, s.ext
        p = s.pad
        for (ex, ey, bit_hard, bit_resv) in ((wx, wy, F_WIRE_HARD, F_WIRE_RESV), (p, p, F_VIA_HARD, F_VIA_RESV)):
            i0, i1 = self._range(xs, bb[0] - sp - ex, bb[2] + sp + ex)
            j0, j1 = self._range(ys, bb[1] - sp - ey, bb[3] + sp + ey)
            if i0 >= i1 or j0 >= j1:
                continue
            if net < 0:
                fl[j0:j1, i0:i1] |= bit_hard
            else:
                sub_r = rv[j0:j1, i0:i1]
                sub_f = fl[j0:j1, i0:i1]
                other = (sub_f & bit_resv).astype(bool) & (sub_r != net) & (sub_r >= 0)
                sub_f[other] |= bit_hard
                free = ~other
                sub_f[free] |= bit_resv
                # keep a soft reservation's owner only where it is this net
                sub_r[free & ((sub_f & (F_WIRE_RESV | F_VIA_RESV)) != 0)] = net


# ---------------------------------------------------------------------------
# Pure-Python kernel (mirror of _droute.cpp)
# ---------------------------------------------------------------------------

class _PyKernel:
    def __init__(self, nx: int, ny: int, x0: float, y0: float, dx: float, dy: float, layers: list) -> None:
        self.nx, self.ny, self.x0, self.y0, self.dx, self.dy = nx, ny, x0, y0, dx, dy
        self.L = []
        off = 0
        for d, ts, as_, cf, excl, vc in layers:
            si, sj = (as_, ts) if d == 0 else (ts, as_)
            ni = (nx - 1) // si + 1
            nj = (ny - 1) // sj + 1
            step = si * dx if d == 0 else sj * dy
            cross = sj * dy if d == 0 else si * dx
            self.L.append({"dir": d, "si": si, "sj": sj, "ni": ni, "nj": nj, "off": off,
                           "step": step, "cf": cf, "excl": excl, "vc": [tuple(v) for v in vc],
                           "cross": cross, "ww": 0.0})
            off += ni * nj
        self.N = off
        self.offs = [L["off"] for L in self.L]
        self.flags = [0] * off
        self.resv = [-1] * off
        self.occ = [0] * off
        self.vocc = [0] * off
        self.hist = [0.0] * off
        self.mark = [-1] * off
        self.owner = [-1] * off
        self.stamp = 0
        self.pres = 0.5
        self.patience = 4

    def num_nodes(self) -> int:
        return self.N

    def set_patience(self, p) -> None:
        self.patience = int(p)

    def set_verbose(self, v) -> None:
        self.verbose = bool(v)

    def set_wrong_way(self, ww) -> None:
        for L, w in zip(self.L, ww):
            L["ww"] = float(w)

    def set_flags(self, f, r) -> None:
        self.flags = [int(v) for v in np.asarray(f).tolist()]
        self.resv = [int(v) for v in np.asarray(r).tolist()]

    def set_params(self, via_cost, pen_unit, pin_pen, hist_inc, pres0, pres_mult, max_iters, m0, m1) -> None:
        self.via_cost, self.pen, self.pin_pen, self.hist_inc = via_cost, pen_unit, pin_pen, hist_inc
        self.pres0, self.pres_mult, self.max_iters, self.m0, self.m1 = pres0, pres_mult, max_iters, m0, m1

    def set_nets(self, pins, pin_via) -> None:
        self.pins = pins
        self.pin_via = pin_via
        self.routes = [self._empty() for _ in pins]

    @staticmethod
    def _empty() -> dict:
        return {"nodes": [], "via": [], "ea": [], "eb": [], "access": [], "failed": False}

    def net_result(self, n: int):
        R = self.routes[n]
        return R["nodes"], R["via"], R["ea"], R["eb"], R["access"], R["failed"]

    # helpers
    def layer_of(self, g: int) -> int:
        l = 0
        offs = self.offs
        while l + 1 < len(offs) and g >= offs[l + 1]:
            l += 1
        return l

    def base_ij(self, g: int, l: int) -> Tuple[int, int]:
        L = self.L[l]
        k = g - L["off"]
        return (k % L["ni"]) * L["si"], (k // L["ni"]) * L["sj"]

    def node_at(self, l: int, i: int, j: int) -> int:
        L = self.L[l]
        if i < 0 or j < 0 or i >= self.nx or j >= self.ny:
            return -1
        if i % L["si"] or j % L["sj"]:
            return -1
        return L["off"] + (j // L["sj"]) * L["ni"] + i // L["si"]

    def offset_node(self, l: int, i: int, j: int, da: int, dc: int) -> int:
        L = self.L[l]
        if L["dir"] == 0:
            return self.node_at(l, i + da * L["si"], j + dc * L["sj"])
        return self.node_at(l, i + dc * L["si"], j + da * L["sj"])

    def mine(self, n: int) -> bool:
        return (self.mark[n] >> 1) == self.stamp

    def others(self, n: int) -> int:
        return self.occ[n] - (1 if self.mine(n) else 0)

    def others_via(self, n: int) -> int:
        return self.vocc[n] - (1 if (self.mine(n) and (self.mark[n] & 1)) else 0)

    def node_cost(self, n: int, l: int, i: int, j: int, via: bool, net: int) -> float:
        f = self.flags[n]
        if f & F_WIRE_HARD:
            return math.inf
        if (f & F_WIRE_RESV) and self.resv[n] != net:
            return math.inf
        if via:
            if f & F_VIA_HARD:
                return math.inf
            if (f & F_VIA_RESV) and self.resv[n] != net:
                return math.inf
        c = self.hist[n]
        if (f & F_SOFT_RESV) and self.resv[n] != net:
            c += self.pin_pen
        conf = self.others(n)
        L = self.L[l]
        for d in range(1, L["excl"] + 1):
            a = self.offset_node(l, i, j, d, 0)
            if a >= 0:
                conf += self.others(a)
            b = self.offset_node(l, i, j, -d, 0)
            if b >= 0:
                conf += self.others(b)
        if via:
            for da, dc in L["vc"]:
                a = self.offset_node(l, i, j, da, dc)
                if a >= 0:
                    conf += self.others_via(a)
        if conf > 0:
            c += self.pres * self.pen * conf
        return c

    def _mark_via(self, net: int, n: int) -> None:
        if self.mark[n] & 1:
            return
        self.mark[n] |= 1
        self.vocc[n] += 1
        R = self.routes[net]
        for k in range(len(R["nodes"]) - 1, -1, -1):
            if R["nodes"][k] == n:
                R["via"][k] = 1
                break

    def add_usage(self, net: int, n: int, via: bool) -> None:
        R = self.routes[net]
        if not self.mine(n):
            self.mark[n] = self.stamp * 2
            self.occ[n] += 1
            R["nodes"].append(n)
            R["via"].append(0)
        if via:
            self._mark_via(net, n)
        # the same net on the layer directly above/below at this point gets a
        # cut in the extracted geometry: account both nodes as via pads
        l = self.layer_of(n)
        i, j = self.base_ij(n, l)
        for l2 in (l - 1, l + 1):
            if 0 <= l2 < len(self.L):
                m = self.node_at(l2, i, j)
                if m >= 0 and self.mine(m):
                    self._mark_via(net, n)
                    self._mark_via(net, m)

    def rip(self, net: int) -> None:
        R = self.routes[net]
        for n, v in zip(R["nodes"], R["via"]):
            if self.occ[n]:
                self.occ[n] -= 1
            if v and self.vocc[n]:
                self.vocc[n] -= 1
        self.routes[net] = self._empty()

    def find_conflicts(self, order: Sequence[int], cnodes: List[int]) -> List[int]:
        bad = [0] * len(self.pins)
        owner = self.owner
        for net in order:
            for n in self.routes[net]["nodes"]:
                if owner[n] == -1:
                    owner[n] = net
                elif owner[n] != net:
                    bad[net] = 1
                    bad[owner[n]] = 1
                    cnodes.append(n)
        for net in order:
            R = self.routes[net]
            for n, v in zip(R["nodes"], R["via"]):
                l = self.layer_of(n)
                i, j = self.base_ij(n, l)
                L = self.L[l]
                for d in range(-L["excl"], L["excl"] + 1):
                    if d == 0:
                        continue
                    a = self.offset_node(l, i, j, d, 0)
                    if a >= 0 and owner[a] >= 0 and owner[a] != net:
                        bad[net] = 1
                        bad[owner[a]] = 1
                        cnodes.append(n)
                if v:
                    for da, dc in L["vc"]:
                        a = self.offset_node(l, i, j, da, dc)
                        if a >= 0 and self.vocc[a] and owner[a] >= 0 and owner[a] != net:
                            bad[net] = 1
                            bad[owner[a]] = 1
                            cnodes.append(n)
        for net in order:
            for n in self.routes[net]["nodes"]:
                owner[n] = -1
        return [net for net in order if bad[net]]

    def add_neighbours(self, order, cnodes, rad: int, cnets: List[int]) -> None:
        """Stagnation breaker: also rip nets with wiring within ``rad`` base steps of a conflict."""
        near = set()
        for n in cnodes:
            l = self.layer_of(n)
            i, j = self.base_ij(n, l)
            for dj in range(-rad, rad + 1):
                for di in range(-rad, rad + 1):
                    near.add((i + di, j + dj))
        inn = set(cnets)
        for net in order:
            if net in inn:
                continue
            for n in self.routes[net]["nodes"]:
                l = self.layer_of(n)
                if self.base_ij(n, l) in near:
                    inn.add(net)
                    cnets.append(net)
                    break

    def conflicts(self, order):
        cn: List[int] = []
        nets = self.find_conflicts(order, cn)
        return nets, cn

    def route(self, order: Sequence[int]) -> List[int]:
        history: List[int] = []
        self.pres = self.pres0
        for n in order:
            self.route_net(n)
        rank = [0] * len(self.pins)
        for k, n in enumerate(order):
            rank[n] = k
        best_cnt = math.inf
        best_routes = None
        stall = 0
        last_cnt = 0
        it = 0
        while it <= self.max_iters:
            cnodes: List[int] = []
            cnets = self.find_conflicts(order, cnodes)
            history.append(len(cnets))
            last_cnt = len(cnets)
            if getattr(self, "verbose", False):
                print(f"[droute] iter {it}: {len(cnets)} nets in conflict, {len(cnodes)} nodes", flush=True)
            if len(cnets) < best_cnt:
                best_cnt = len(cnets)
                stall = 0
                if cnets:
                    best_routes = [dict(R, nodes=list(R["nodes"]), via=list(R["via"]), ea=list(R["ea"]),
                                        eb=list(R["eb"]), access=list(R["access"])) for R in self.routes]
            else:
                stall += 1
            if not cnets or it == self.max_iters or stall >= self.patience:
                break
            for n in cnodes:
                self.hist[n] += self.hist_inc
            self.pres *= self.pres_mult
            if stall > 0:
                self.add_neighbours(order, cnodes, min(2 * stall, 8), cnets)
            cnets.sort(key=lambda a: rank[a])
            for n in cnets:
                self.rip(n)
            for n in cnets:
                self.route_net(n)
            it += 1
        if last_cnt > best_cnt and best_routes is not None:
            for n in order:
                self.rip(n)
            self.routes = best_routes
            for R in self.routes:
                for n, v in zip(R["nodes"], R["via"]):
                    self.occ[n] += 1
                    if v:
                        self.vocc[n] += 1
            history.append(best_cnt)
        return history

    # region
    def make_region(self, i0: int, i1: int, j0: int, j1: int) -> dict:
        R = {"i0": max(0, i0), "i1": min(self.nx - 1, i1), "j0": max(0, j0), "j1": min(self.ny - 1, j1)}
        li0, lj0, lw, lh, loff = [], [], [], [], []
        off = 0
        for L in self.L:
            a0 = (R["i0"] + L["si"] - 1) // L["si"]
            a1 = R["i1"] // L["si"]
            b0 = (R["j0"] + L["sj"] - 1) // L["sj"]
            b1 = R["j1"] // L["sj"]
            w = max(0, a1 - a0 + 1)
            h = max(0, b1 - b0 + 1)
            li0.append(a0); lj0.append(b0); lw.append(w); lh.append(h); loff.append(off)
            off += w * h
        R.update(li0=li0, lj0=lj0, lw=lw, lh=lh, loff=loff, size=off)
        return R

    def to_local(self, R: dict, l: int, i: int, j: int) -> int:
        if i < R["i0"] or i > R["i1"] or j < R["j0"] or j > R["j1"]:
            return -1
        return self.node_at(l, i, j)

    def from_local(self, R: dict, g: int) -> Tuple[int, int, int]:
        l = self.layer_of(g)
        i, j = self.base_ij(g, l)
        return l, i, j

    def search(self, net, Rg, sources, targets, tvia):
        dist: Dict[int, float] = defaultdict(lambda: math.inf)
        prev: Dict[int, int] = {}
        tcost: Dict[int, float] = {}
        tx0, tx1, ty0, ty1 = math.inf, -math.inf, math.inf, -math.inf
        any_t = False
        for node, cst in targets:
            l = self.layer_of(node)
            i, j = self.base_ij(node, l)
            loc = self.to_local(Rg, l, i, j)
            if loc < 0:
                continue
            old = tcost.get(loc, -1.0)
            if old < 0 or cst < old:
                tcost[loc] = cst
            x = self.x0 + i * self.dx
            y = self.y0 + j * self.dy
            tx0 = min(tx0, x); tx1 = max(tx1, x)
            ty0 = min(ty0, y); ty1 = max(ty1, y)
            any_t = True
        if not any_t:
            return None
        x0, y0, dx, dy = self.x0, self.y0, self.dx, self.dy

        def h(i: int, j: int) -> float:
            x = x0 + i * dx
            y = y0 + j * dy
            hx = (tx0 - x) if x < tx0 else ((x - tx1) if x > tx1 else 0.0)
            hy = (ty0 - y) if y < ty0 else ((y - ty1) if y > ty1 else 0.0)
            return hx + hy

        pq: list = []
        seq = 0
        for node, cst in sources:
            l = self.layer_of(node)
            i, j = self.base_ij(node, l)
            loc = self.to_local(Rg, l, i, j)
            if loc < 0:
                continue
            if cst < dist[loc]:
                dist[loc] = cst
                prev[loc] = -1
                heapq.heappush(pq, (cst + h(i, j), -cst, seq, cst, loc))
                seq += 1
        best = math.inf
        best_loc = -1
        nL = len(self.L)
        while pq:
            f, _ng, _s, gi, u = heapq.heappop(pq)
            if f >= best:
                break
            g = dist[u]
            if gi > g:
                continue
            l, i, j = self.from_local(Rg, u)
            gu = self.node_at(l, i, j)
            tc = tcost.get(u)
            if tc is not None:
                c = self.node_cost(gu, l, i, j, tvia, net)
                tot = g + tc + c
                if tot < best:
                    best = tot
                    best_loc = u
            L = self.L[l]
            for d in (-1, 1):
                ni, nj = i, j
                if L["dir"] == 0:
                    ni += d * L["si"]
                else:
                    nj += d * L["sj"]
                v = self.to_local(Rg, l, ni, nj)
                if v < 0:
                    continue
                gv = self.node_at(l, ni, nj)
                c = self.node_cost(gv, l, ni, nj, False, net)
                if c == math.inf:
                    continue
                nd = g + L["step"] * L["cf"] + c
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd + h(ni, nj), -nd, seq, nd, v))
                    seq += 1
            if L["ww"] > 0:
                for d in (-1, 1):
                    ni, nj = i, j
                    if L["dir"] == 0:
                        nj += d * L["sj"]
                    else:
                        ni += d * L["si"]
                    v = self.to_local(Rg, l, ni, nj)
                    if v < 0:
                        continue
                    gv = self.node_at(l, ni, nj)
                    c = self.node_cost(gv, l, ni, nj, False, net)
                    if c == math.inf:
                        continue
                    nd = g + L["cross"] * L["ww"] + c
                    if nd < dist[v]:
                        dist[v] = nd
                        prev[v] = u
                        heapq.heappush(pq, (nd + h(ni, nj), -nd, seq, nd, v))
                        seq += 1
            for d in (-1, 1):
                nl = l + d
                if nl < 0 or nl >= nL:
                    continue
                v = self.to_local(Rg, nl, i, j)
                if v < 0:
                    continue
                gv = self.node_at(nl, i, j)
                cu = self.node_cost(gu, l, i, j, True, net)
                if cu == math.inf:
                    continue
                cv = self.node_cost(gv, nl, i, j, True, net)
                if cv == math.inf:
                    continue
                nd = g + self.via_cost + cu + cv
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd + h(i, j), -nd, seq, nd, v))
                    seq += 1
        if best_loc < 0:
            return None
        self.last_cost = best
        path = []
        u = best_loc
        while u >= 0:
            l, i, j = self.from_local(Rg, u)
            path.append(self.node_at(l, i, j))
            u = prev.get(u, -1)
        path.reverse()
        l, i, j = self.from_local(Rg, best_loc)
        return path, self.node_at(l, i, j)

    def bbox_of(self, v, box):
        i0, i1, j0, j1 = box
        for node, _c in v:
            l = self.layer_of(node)
            i, j = self.base_ij(node, l)
            i0 = min(i0, i); i1 = max(i1, i)
            j0 = min(j0, j); j1 = max(j1, j)
        return [i0, i1, j0, j1]

    def route_net(self, net: int) -> None:
        R = self._empty()
        self.routes[net] = R
        P = self.pins[net]
        R["access"] = [-1] * len(P)
        self.stamp += 1
        if len(P) < 2:
            return
        cx = [0.0] * len(P)
        cy = [0.0] * len(P)
        usable = [False] * len(P)
        for p in range(len(P)):
            if not P[p]:
                continue
            i0, i1, j0, j1 = self.bbox_of(P[p], [self.nx, -1, self.ny, -1])
            cx[p] = 0.5 * (i0 + i1) * self.dx
            cy[p] = 0.5 * (j0 + j1) * self.dy
            usable[p] = True
        first = next((p for p in range(len(P)) if usable[p]), -1)
        if first < 0:
            return
        done = [False] * len(P)
        done[first] = True
        connected = [first]
        tree_empty = True
        while True:
            nxt = -1
            bd = math.inf
            for p in range(len(P)):
                if done[p] or not usable[p]:
                    continue
                for c in connected:
                    d = abs(cx[p] - cx[c]) + abs(cy[p] - cy[c])
                    if d < bd:
                        bd = d
                        nxt = p
            if nxt < 0:
                break
            done[nxt] = True
            T = P[nxt]
            hit = -1
            if not tree_empty:
                for node, _c in T:
                    if self.mine(node):
                        hit = node
                        break
            if hit >= 0:
                self.add_usage(net, hit, bool(self.pin_via[net][nxt]))
                R["access"][nxt] = hit
                connected.append(nxt)
                continue
            ti0, ti1, tj0, tj1 = self.bbox_of(T, [self.nx, -1, self.ny, -1])
            si0, si1, sj0, sj1 = ti0, ti1, tj0, tj1
            if tree_empty:
                # the first pin's access node pays its own occupancy (via pad
                # spacing to other nets' access vias, history, soft reserves)
                fvia = bool(self.pin_via[net][first])
                src = []
                for n0, c0 in P[first]:
                    l0 = self.layer_of(n0)
                    i0, j0 = self.base_ij(n0, l0)
                    c = self.node_cost(n0, l0, i0, j0, fvia, net)
                    if c < math.inf:
                        src.append((n0, c0 + c))
                if not src:
                    src = list(P[first])
                si0, si1, sj0, sj1 = self.bbox_of(src, [si0, si1, sj0, sj1])
            else:
                src = []
                bestn = -1
                bestd = -1
                for n in R["nodes"]:
                    l = self.layer_of(n)
                    i, j = self.base_ij(n, l)
                    ddx = ti0 - i if i < ti0 else (i - ti1 if i > ti1 else 0)
                    ddy = tj0 - j if j < tj0 else (j - tj1 if j > tj1 else 0)
                    d = ddx * 3 + ddy * 4
                    if bestd < 0 or d < bestd:
                        bestd = d
                        bestn = n
                l = self.layer_of(bestn)
                i, j = self.base_ij(bestn, l)
                si0 = min(si0, i); si1 = max(si1, i)
                sj0 = min(sj0, j); sj1 = max(sj1, j)
            res = None
            best_cost = math.inf
            for attempt in range(3):
                if res is not None:
                    if attempt == 2:
                        break
                    if not any(self.others(n) > 0 for n in res[0]):
                        break
                m = self.m0 if attempt == 0 else (self.m1 if attempt == 1 else 1e9)
                mi = int(min(1e8, math.ceil(m / self.dx)))
                mj = int(min(1e8, math.ceil(m / self.dy)))
                Rg = self.make_region(si0 - mi, si1 + mi, sj0 - mj, sj1 + mj)
                if not tree_empty:
                    src = []
                    for n in R["nodes"]:
                        l = self.layer_of(n)
                        i, j = self.base_ij(n, l)
                        if self.to_local(Rg, l, i, j) >= 0:
                            src.append((n, 0.0))
                got = self.search(net, Rg, src, T, bool(self.pin_via[net][nxt]))
                if got is not None and self.last_cost < best_cost:
                    best_cost = self.last_cost
                    res = got
            if res is None:
                R["failed"] = True
                continue
            path, goal = res
            if tree_empty:
                self.add_usage(net, path[0], bool(self.pin_via[net][first]))
                for node, _c in P[first]:
                    if node == path[0]:
                        R["access"][first] = node
                        break
                tree_empty = False
            for k, n in enumerate(path):
                v = False
                if k + 1 < len(path) and self.layer_of(path[k + 1]) != self.layer_of(n):
                    v = True
                if k > 0 and self.layer_of(path[k - 1]) != self.layer_of(n):
                    v = True
                self.add_usage(net, n, v)
                if k > 0:
                    R["ea"].append(path[k - 1])
                    R["eb"].append(n)
            self.add_usage(net, goal, bool(self.pin_via[net][nxt]))
            R["access"][nxt] = goal
            connected.append(nxt)


def _make_kernel(grid: RouteGrid, force_python: bool = False):
    from pnr_tool.native import droute as _native_droute

    mod = None if force_python else _native_droute()
    args = (grid.nx, grid.ny, grid.x0, grid.y0, grid.dx, grid.dy, grid.kernel_layers())
    if mod is not None:
        return mod.DRouter(*args), True
    return _PyKernel(*args), False


# ---------------------------------------------------------------------------
# Pin geometry
# ---------------------------------------------------------------------------

def _cell_rects(design: DesignObject, inst: str, key: str, pin: Optional[str] = None) -> List[Tuple[str, BBox]]:
    placed = design.instances.get(inst)
    if placed is None:
        return []
    ctype = design.cells.get(inst, {}).get("cell_type", "")
    lib = (design.library.get("cells") or {}).get(ctype, {})
    w = float(placed.get("width") or lib.get("width") or 0.0)
    h = float(placed.get("height") or lib.get("height") or 0.0)
    ori = str(placed.get("orientation") or "N")
    ox, oy = float(placed["x"]), float(placed["y"])
    if key == "obs":
        rects = lib.get("obs") or []
    else:
        rects = (((lib.get("pins") or {}).get(pin) or {}).get("rects")) or []
    out = []
    for r in rects:
        try:
            ax, ay = mirror_local(float(r["x1"]), float(r["y1"]), w, h, ori)
            bx, by = mirror_local(float(r["x2"]), float(r["y2"]), w, h, ori)
        except (KeyError, TypeError, ValueError):
            continue
        out.append((str(r.get("layer") or "li1"), (ox + min(ax, bx), oy + min(ay, by), ox + max(ax, bx), oy + max(ay, by))))
    return out


class _ShapeHash:
    """Bucketed rectangles for near-neighbour queries."""

    def __init__(self, bucket: float = 2.0) -> None:
        self.b = bucket
        self.cells: Dict[Tuple[int, int], List[Tuple[BBox, Any]]] = defaultdict(list)

    def add(self, bb: BBox, tag: Any) -> None:
        b = self.b
        for gx in range(int(math.floor(bb[0] / b)), int(math.floor(bb[2] / b)) + 1):
            for gy in range(int(math.floor(bb[1] / b)), int(math.floor(bb[3] / b)) + 1):
                self.cells[(gx, gy)].append((bb, tag))

    def near(self, bb: BBox, halo: float) -> Iterable[Tuple[BBox, Any]]:
        b = self.b
        seen: Set[int] = set()
        for gx in range(int(math.floor((bb[0] - halo) / b)), int(math.floor((bb[2] + halo) / b)) + 1):
            for gy in range(int(math.floor((bb[1] - halo) / b)), int(math.floor((bb[3] + halo) / b)) + 1):
                for item in self.cells.get((gx, gy), ()):
                    if id(item) in seen:
                        continue
                    seen.add(id(item))
                    yield item


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

# via pads of fixed nets, memoised across windowed repair jobs (see _Job._fixed_pads)
_PAD_CACHE: Dict[str, Tuple[List[dict], int, List[Tuple[str, BBox]]]] = {}
_BOX_CACHE: Dict[str, Tuple[List[dict], int, List[BBox]]] = {}


def _dcfg(config: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(DEFAULTS)
    out.update(((config.get("routing") or {}).get("detail")) or {})
    return out


def _is_power(pin: str) -> bool:
    return pin.upper() in ("VPWR", "VGND", "VPB", "VNB", "VDD", "VSS")


class _Job:
    """All state of one detailed-routing run (full or incremental)."""

    def __init__(self, design: DesignObject, config: Dict[str, Any], nets: List[str],
                 fixed: Dict[str, List[dict]], force_python: bool = False,
                 window: Optional[BBox] = None) -> None:
        self.design = design
        self.window = window
        self.config = config
        self.dcfg = _dcfg(config)
        self.grid = RouteGrid(design, self.dcfg)
        self.nets = nets
        self.net_id = {n: k for k, n in enumerate(nets)}
        self.fixed = fixed
        self.force_python = force_python
        self.stats: Dict[str, Any] = {}

    def _in_win(self, bb: BBox, halo: float = 2.0) -> bool:
        w = self.window
        return w is None or not (bb[2] < w[0] - halo or bb[0] > w[2] + halo or bb[3] < w[1] - halo or bb[1] > w[3] + halo)

    def _inst_in_win(self, inst: str) -> bool:
        if self.window is None:
            return True
        pl = self.design.instances.get(inst) or {}
        x, y = float(pl.get("x", 0.0)), float(pl.get("y", 0.0))
        return self._in_win((x, y, x + float(pl.get("width", 0.0)), y + float(pl.get("height", 0.0))))

    def _seal_window(self, flags: np.ndarray) -> None:
        """Windowed (repair) runs: nodes outside the window are not routable."""
        if self.window is None:
            return
        g = self.grid
        w = self.window
        for s in g.layers:
            xs, ys = g.xs(s), g.ys(s)
            outx = (xs < w[0]) | (xs > w[2])
            outy = (ys < w[1]) | (ys > w[3])
            v = flags[s.off : s.off + s.ni * s.nj].reshape(s.nj, s.ni)
            v[outy, :] |= F_WIRE_HARD | F_VIA_HARD
            v[:, outx] |= F_WIRE_HARD | F_VIA_HARD

    # -- obstacles -------------------------------------------------------
    def _obstacles(self, blk: _Blocker, strict: bool) -> None:
        from pnr_tool.checkers.drc import inflate_segment

        g = self.grid
        tech = g.tech
        names = set(g.by_name)
        for seg in (self.design.power_grid or {}).get("segments") or []:
            layer = str(seg.get("layer", ""))
            if layer not in names:
                continue
            if self.window is not None:
                x0, x1 = sorted((float(seg["x1"]), float(seg["x2"])))
                y0, y1 = sorted((float(seg["y1"]), float(seg["y2"])))
                if not self._in_win((x0, y0, x1, y1), halo=4.0):
                    continue
            w = max(float(seg.get("width_um") or 0.0), _width(tech, layer))
            blk.block(layer, inflate_segment(seg, w))
        design = self.design
        for inst in design.instances:
            if not self._inst_in_win(inst):
                continue
            for layer, bb in _cell_rects(design, inst, "obs"):
                if layer in names:
                    blk.block(layer, bb, -1, None if strict else 0.0)
        # pin metal on routing layers: reserved for its net, else blocked
        for inst, info in design.cells.items():
            if inst not in design.instances or not self._inst_in_win(inst):
                continue
            ctype = info.get("cell_type", "")
            lib = (design.library.get("cells") or {}).get(ctype, {})
            pmap = info.get("pins") or {}
            for pname in (lib.get("pins") or {}):
                rects = [r for r in _cell_rects(design, inst, "pin", pname) if r[0] in names]
                if not rects:
                    continue
                net = pmap.get(pname)
                nid = self.net_id.get(net, -1) if net else -1
                for layer, bb in rects:
                    if nid >= 0:
                        blk.block(layer, bb, nid)
                    elif net and net in self.fixed:
                        blk.block(layer, bb)  # pin of a net we do not route
                    elif net is None or _is_power(pname):
                        blk.block(layer, bb)
                    else:
                        blk.block(layer, bb)
        # geometry of nets that stay as they are (incremental mode)
        if self.fixed:
            from pnr_tool.checkers.drc import _infer_vias, _via_pads

            class _Shim:
                pass

            fixed = self.fixed
            if self.window is not None:
                fixed = {}
                for net, segs in self.fixed.items():
                    hit = _BOX_CACHE.get(net)
                    if hit is None or hit[0] is not segs or hit[1] != len(segs):
                        boxes = []
                        for seg in segs:
                            x0, x1 = sorted((float(seg["x1"]), float(seg["x2"])))
                            y0, y1 = sorted((float(seg["y1"]), float(seg["y2"])))
                            boxes.append((x0, y0, x1, y1))
                        hit = _BOX_CACHE[net] = (segs, len(segs), boxes)
                    if any(self._in_win(b) for b in hit[2]):
                        fixed[net] = segs
            shim = _Shim()
            shim.routing = fixed
            shim.tech = tech
            for net, segs in fixed.items():
                for seg in segs:
                    layer = str(seg.get("layer"))
                    if layer in names:
                        w = float(seg.get("width_um") or _width(tech, layer))
                        blk.block(layer, inflate_segment(seg, w, extend=True))
            for pad in self._fixed_pads(fixed, tech):
                if pad[0] in names:
                    blk.block(pad[0], pad[1])

    def _fixed_pads(self, fixed: Dict[str, List[dict]], tech: dict) -> List[Tuple[str, BBox]]:
        """Via pads of the fixed nets; per-net results are memoised while a
        net's segment list is unchanged (repair runs re-use most of them)."""
        from pnr_tool.checkers.drc import _infer_vias, _via_pads

        class _Shim:
            pass

        out: List[Tuple[str, BBox]] = []
        todo: Dict[str, List[dict]] = {}
        for net, segs in fixed.items():
            hit = _PAD_CACHE.get(net)
            if hit is not None and hit[0] is segs and hit[1] == len(segs):
                out.extend(hit[2])
            else:
                todo[net] = segs
        if todo:
            shim = _Shim()
            shim.routing = todo
            shim.tech = tech
            per: Dict[str, List[Tuple[str, BBox]]] = defaultdict(list)
            for pad in _via_pads(_infer_vias(shim, tech), tech):
                per[pad.net].append((pad.layer, pad.bbox))
            for net, segs in todo.items():
                pads = per.get(net, [])
                if self.window is not None:  # memoise only in repair runs
                    _PAD_CACHE[net] = (segs, len(segs), pads)
                out.extend(pads)
        return out

    # -- pin access ------------------------------------------------------
    def _li1_hash(self) -> _ShapeHash:
        hsh = _ShapeHash(2.0)
        design = self.design
        for inst, info in design.cells.items():
            if inst not in design.instances or not self._inst_in_win(inst):
                continue
            ctype = info.get("cell_type", "")
            lib = (design.library.get("cells") or {}).get(ctype, {})
            pmap = info.get("pins") or {}
            for layer, bb in _cell_rects(design, inst, "obs"):
                if layer in ("li1", "mcon"):
                    hsh.add(bb, (layer, None, inst))
            for pname in (lib.get("pins") or {}):
                net = pmap.get(pname)
                for layer, bb in _cell_rects(design, inst, "pin", pname):
                    if layer == "li1":
                        hsh.add(bb, ("li1", net if net else f"__nc:{inst}/{pname}", inst))
        return hsh

    def _pin_candidates(self, inst: str, pin: str, net: str, nid: int, flags_s: np.ndarray,
                        flags_o: np.ndarray, li1: _ShapeHash, resv: np.ndarray) -> Tuple[List[Tuple[int, float]], int, List[dict], List[Tuple[str, BBox]]]:
        """(candidates, pin_via, extra segments per candidate, reserved rects)."""
        g = self.grid
        rects = _cell_rects(self.design, inst, "pin", pin)
        if not rects:
            return [], 0, [], []
        names = g.by_name
        first = g.layers[0]
        max_acc = int(self.dcfg.get("max_access", 4))
        on_layer = [bb for l, bb in rects if l in names]
        if on_layer:
            # pin metal on a routing layer: any node inside it
            out = []
            for l, bb in rects:
                s = names.get(l)
                if s is None:
                    continue
                xs, ys = g.xs(s), g.ys(s)
                i0, i1 = np.searchsorted(xs, bb[0] - 1e-9), np.searchsorted(xs, bb[2] + 1e-9)
                j0, j1 = np.searchsorted(ys, bb[1] - 1e-9), np.searchsorted(ys, bb[3] + 1e-9)
                cxp, cyp = (bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5
                for jj in range(j0, j1):
                    for ii in range(i0, i1):
                        n = s.off + jj * s.ni + ii
                        if flags_s[n] & F_WIRE_HARD:
                            continue
                        if (flags_s[n] & F_WIRE_RESV) and resv[n] != nid:
                            continue
                        out.append((n, abs(xs[ii] - cxp) * 0.1 + abs(ys[jj] - cyp) * 0.1))
            out.sort(key=lambda t: (t[1], t[0]))
            return out[:max_acc], 0, [], []
        li1_rects = [bb for l, bb in rects if l == "li1"]
        if not li1_rects:
            return [], 0, [], []
        s = first
        xs, ys = g.xs(s), g.ys(s)
        cut_h = g.access_cut * 0.5
        lp = g.li1_pad
        li1_sp = _spacing(g.tech, "li1")
        mcon_sp = 0.19
        scored: List[Tuple[float, int]] = []
        seen: Set[int] = set()

        def li1_penalty(x: float, y: float) -> Optional[float]:
            pad = (x - lp, y - lp, x + lp, y + lp)
            cut = (x - cut_h, y - cut_h, x + cut_h, y + cut_h)
            pen = 0.0
            for bb, (layer, owner, _inst) in li1.near(pad, max(li1_sp, mcon_sp)):
                if layer == "mcon":
                    gap = _edge_gap(cut, bb)
                    if gap < 0:
                        return None
                    if gap < mcon_sp:
                        pen += 2.0
                    continue
                if owner == net:
                    continue
                gap = _edge_gap(pad, bb)
                if gap <= 1e-9:
                    return None
                if gap < li1_sp:
                    pen += 1.0
            return pen

        for tier, flags in ((0, flags_s), (1, flags_o)):
            for bb in li1_rects:
                i0, i1 = np.searchsorted(xs, bb[0] - 1e-9), np.searchsorted(xs, bb[2] + 1e-9)
                j0, j1 = np.searchsorted(ys, bb[1] - 1e-9), np.searchsorted(ys, bb[3] + 1e-9)
                for jj in range(j0, j1):
                    for ii in range(i0, i1):
                        n = s.off + jj * s.ni + ii
                        if n in seen or flags[n] & (F_WIRE_HARD | F_VIA_HARD):
                            continue
                        if (flags_s[n] & (F_WIRE_RESV | F_VIA_RESV)) and resv[n] != nid:
                            continue
                        x, y = float(xs[ii]), float(ys[jj])
                        pen = li1_penalty(x, y)
                        if pen is None:
                            continue
                        seen.add(n)
                        inside = (bb[0] <= x - cut_h and x + cut_h <= bb[2] and bb[1] <= y - cut_h and y + cut_h <= bb[3])
                        cost = pen + (0.0 if inside else 0.5) + tier * 3.0
                        scored.append((cost, n))
            if scored:
                break
        if scored:
            scored.sort()
            return [(n, c) for c, n in scored[:max_acc]], 1, [], []
        # off-grid access: via at a 5 nm point inside the pin, met1 stub to a node
        grid5 = float(g.tech.get("mfg_grid_um") or 0.005)
        out: List[Tuple[int, float]] = []
        extras: List[dict] = []
        resv: List[Tuple[str, BBox]] = []
        p1 = s.pad
        for bb in li1_rects:
            xa = round(((bb[0] + bb[2]) * 0.5) / grid5) * grid5
            j0, j1 = np.searchsorted(ys, bb[1] - 1e-9), np.searchsorted(ys, bb[3] + 1e-9)
            for jj in range(j0, j1):
                y = float(ys[jj])
                if li1_penalty(xa, y) is None:
                    continue
                ii = int(np.searchsorted(xs, xa))
                for cand in (ii - 1, ii):
                    if cand < 0 or cand >= s.ni:
                        continue
                    n = s.off + jj * s.ni + cand
                    if flags_o[n] & F_WIRE_HARD:
                        continue
                    out.append((n, abs(float(xs[cand]) - xa) + 1.0))
                    extras.append({"x": xa, "y": y, "node": n})
            if out:
                break
        if not out:
            return [], 1, [], []
        order = sorted(range(len(out)), key=lambda k: (out[k][1], out[k][0]))[:2]
        out = [out[k] for k in order]
        extras = [extras[k] for k in order]
        for e in extras:
            resv.append((s.name, (e["x"] - p1, e["y"] - p1, e["x"] + p1, e["y"] + p1)))
        return out, 0, extras, resv

    def _port_candidates(self, port: str, nid: int, flags: np.ndarray) -> Tuple[List[Tuple[int, float]], Optional[dict]]:
        g = self.grid
        pos = (self.design.meta.get("port_positions") or {}).get(port)
        if pos is None:
            return [], None
        px, py = float(pos[0]), float(pos[1])
        minx, miny, maxx, maxy = g.die
        d = {"L": abs(px - minx), "R": abs(maxx - px), "B": abs(py - miny), "T": abs(maxy - py)}
        side = min(d, key=d.get)
        hs = [s for s in g.layers if s.dir == 0]
        vs = [s for s in g.layers if s.dir == 1]
        if side in ("L", "R"):
            s = hs[1] if len(hs) > 1 else hs[0]
            ys = g.ys(s)
            ii = 0 if side == "L" else s.ni - 1
            js = np.argsort(np.abs(ys - py), kind="stable")[:8]
            out = []
            for jj in js:
                n = s.off + int(jj) * s.ni + ii
                if flags[n] & F_WIRE_HARD:
                    continue
                out.append((n, abs(float(ys[jj]) - py) * 0.5))
                if len(out) >= 3:
                    break
            return out, {"side": side, "layer": s.name}
        s = vs[0]
        xs = g.xs(s)
        jj = 0 if side == "B" else s.nj - 1
        iis = np.argsort(np.abs(xs - px), kind="stable")[:8]
        out = []
        for ii in iis:
            n = s.off + jj * s.ni + int(ii)
            if flags[n] & F_WIRE_HARD:
                continue
            out.append((n, abs(float(xs[ii]) - px) * 0.5))
            if len(out) >= 3:
                break
        return out, {"side": side, "layer": s.name}

    # -- main ------------------------------------------------------------
    def run(self) -> Dict[str, List[dict]]:
        g = self.grid
        design = self.design
        blk = _Blocker(g)
        self._obstacles(blk, strict=True)
        blk_o = _Blocker(g)
        self._obstacles(blk_o, strict=False)
        flags_s, flags_o = blk.flags, blk_o.flags
        self._seal_window(flags_s)
        self._seal_window(flags_o)
        li1 = self._li1_hash()

        pins_all: List[List[List[Tuple[int, float]]]] = []
        pin_via: List[List[int]] = []
        self.pin_keys: List[List[Tuple[str, str]]] = []
        self.offgrid: Dict[Tuple[int, int], Dict[int, dict]] = {}
        self.port_info: Dict[Tuple[int, int], dict] = {}
        no_access: List[str] = []
        extra_resv: List[Tuple[str, BBox, int]] = []
        soft: List[Tuple[int, int]] = []
        for nid, net in enumerate(self.nets):
            ninfo = design.nets.get(net) or {}
            plist = list(ninfo.get("pins") or [])
            drv = ninfo.get("driver")
            if drv is not None:
                key = tuple(drv)
                plist.sort(key=lambda p: 0 if tuple(p) == key else 1)
            cands_net, via_net, keys = [], [], []
            for inst, pin in plist:
                inst, pin = str(inst), str(pin)
                if inst.startswith("PORT:"):
                    c, info = self._port_candidates(inst.split(":", 1)[1], nid, flags_s)
                    pv = 0
                    if info is not None:
                        self.port_info[(nid, len(keys))] = {**info, "port": inst.split(":", 1)[1]}
                else:
                    if inst not in design.instances:
                        continue
                    c, pv, extras, resv = self._pin_candidates(inst, pin, net, nid, flags_s, flags_o, li1, blk.resv)
                    if extras:
                        self.offgrid[(nid, len(keys))] = {e["node"]: e for e in extras}
                    for layer, bb in resv:
                        extra_resv.append((layer, bb, nid))
                if not c:
                    no_access.append(f"{inst}/{pin}")
                for n, _c in c:
                    soft.append((n, nid))
                cands_net.append(c)
                via_net.append(pv)
                keys.append((inst, pin))
            pins_all.append(cands_net)
            pin_via.append(via_net)
            self.pin_keys.append(keys)
        # tier-1 access nodes are only spacing-blocked: open them for their net
        for nid, cands in enumerate(pins_all):
            for c in cands:
                for n, _cost in c:
                    if flags_s[n] & (F_WIRE_HARD | F_VIA_HARD):
                        flags_s[n] = (flags_s[n] & (0xFF ^ (F_WIRE_HARD | F_VIA_HARD))) | F_WIRE_RESV | F_VIA_RESV
                        blk.resv[n] = nid
        for layer, bb, nid in extra_resv:
            blk.block(layer, bb, nid, 0.0)
        for n, nid in soft:
            if blk.resv[n] < 0:
                blk.resv[n] = nid
                flags_s[n] |= F_SOFT_RESV
            elif blk.resv[n] == nid:
                flags_s[n] |= F_SOFT_RESV

        d = self.dcfg
        ww = dict(d.get("wrong_way") or {})

        def make():
            k, nat = _make_kernel(g, self.force_python)
            k.set_flags(flags_s, blk.resv)
            k.set_wrong_way([float(ww.get(s.name, 0.0)) for s in g.layers])
            k.set_verbose(bool(d.get("verbose", True)))
            k.set_patience(int(d.get("patience", 4)))
            k.set_params(float(d["via_cost"]), float(d["pen_unit"]), float(d["pin_pen"]), float(d["hist_inc"]),
                         float(d["pres0"]), float(d["pres_mult"]), int(d["max_iters"]),
                         float(d["margin0_um"]), float(d["margin1_um"]))
            k.set_nets(pins_all, pin_via)
            return k, nat

        def span(nid: int) -> Tuple[float, int, str]:
            xs, ys = [], []
            for c in pins_all[nid]:
                if c:
                    _s, _i, _j, x, y = g.node_xy(c[0][0])
                    xs.append(x)
                    ys.append(y)
            hp = (max(xs) - min(xs) + max(ys) - min(ys)) if xs else 0.0
            return (hp, len(xs), self.nets[nid])

        base = sorted(range(len(self.nets)), key=span)
        # repair runs try several net orders on the same obstacles: a
        # different order breaks first-come pin-access deadlocks
        seeds = [int(v) for v in (d.get("order_seeds") or [d.get("order_seed", 0) or 0])]
        best = None
        for seed in seeds:
            order = list(base)
            if seed:
                rng = np.random.default_rng(seed)
                order = [base[k] for k in rng.permutation(len(base))]
            kern, native = make()
            history = kern.route(order)
            cnets, cnodes = kern.conflicts(order)
            if best is None or len(cnets) < len(best[1]):
                best = (kern, cnets, cnodes, history, native)
            if not cnets:
                break
        kern, cnets, cnodes, history, native = best
        self.stats = {
            "native": native,
            "grid": {"nx": g.nx, "ny": g.ny, "nodes": int(g.N), "dx_um": g.dx, "dy_um": g.dy},
            "layers": {s.name: {"excl": s.excl, "via_cross": len(s.via_cross), "pad_um": round(2 * s.pad, 4)} for s in g.layers},
            "conflict_history": [int(v) for v in history],
            "conflict_nets": [self.nets[n] for n in cnets],
            "conflict_nodes": len(set(cnodes)),
            "no_access_pins": no_access,
        }
        return self._extract(kern)

    def _extract(self, kern) -> Dict[str, List[dict]]:
        g = self.grid
        out: Dict[str, List[dict]] = {}
        failed: List[str] = []
        port_pos = dict(self.design.meta.get("port_positions") or {})
        for nid, net in enumerate(self.nets):
            nodes, vias, ea, eb, access, fail = kern.net_result(nid)
            nodes, ea, eb, access = list(nodes), list(ea), list(eb), list(access)
            if fail:
                failed.append(net)
            segs: List[dict] = []
            planar: Dict[int, List[int]] = defaultdict(list)
            brk: Set[int] = set()
            for a, b in zip(ea, eb):
                if g.layer_of(a).idx != g.layer_of(b).idx:
                    brk.add(a)
                    brk.add(b)
                    continue
                planar[a].append(b)
                planar[b].append(a)
            for n, v in zip(nodes, vias):
                if v:
                    brk.add(n)
            for n in access:
                if n >= 0:
                    brk.add(n)
            for n, nb in planar.items():
                if len(nb) != 2:
                    brk.add(n)
                    continue
                _s, _i, _j, x0_, y0_ = g.node_xy(nb[0])
                _s, _i, _j, x1_, y1_ = g.node_xy(nb[1])
                if abs(x0_ - x1_) > 1e-9 and abs(y0_ - y1_) > 1e-9:
                    brk.add(n)  # corner (wrong-way jog)
            used: Set[Tuple[int, int]] = set()
            for n in list(planar):
                if n not in brk and len(planar[n]) == 2:
                    continue
                for m in planar[n]:
                    if (n, m) in used:
                        continue
                    chain = [n, m]
                    used.add((n, m)); used.add((m, n))
                    while chain[-1] not in brk and len(planar[chain[-1]]) == 2:
                        a, b = planar[chain[-1]]
                        nxt = a if a != chain[-2] else b
                        if (chain[-1], nxt) in used:
                            break
                        used.add((chain[-1], nxt)); used.add((nxt, chain[-1]))
                        chain.append(nxt)
                    s0, _i, _j, x1, y1 = g.node_xy(chain[0])
                    _s1, _i, _j, x2, y2 = g.node_xy(chain[-1])
                    segs.append({"layer": s0.name, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "role": "detail"})
            # isolated planar cycles (all degree 2, no break) - emit edge by edge
            for a, b in zip(ea, eb):
                if (a, b) in used or (b, a) in used:
                    continue
                if g.layer_of(a).idx != g.layer_of(b).idx:
                    continue
                s0, _i, _j, x1, y1 = g.node_xy(a)
                _s1, _i, _j, x2, y2 = g.node_xy(b)
                segs.append({"layer": s0.name, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "role": "detail"})
            # via-only nodes need an endpoint on each layer of the stack
            for a, b in zip(ea, eb):
                la, lb = g.layer_of(a), g.layer_of(b)
                if la.idx == lb.idx:
                    continue
                for n in (a, b):
                    if not planar.get(n):
                        s0, _i, _j, x, y = g.node_xy(n)
                        segs.append({"layer": s0.name, "x1": x, "y1": y, "x2": x, "y2": y, "role": "via"})
            # pin access
            for p, n in enumerate(access):
                if n < 0:
                    continue
                key = self.pin_keys[nid][p]
                s0, _i, _j, x, y = g.node_xy(n)
                og = self.offgrid.get((nid, p), {}).get(n)
                if og is not None:
                    xa, ya = og["x"], og["y"]
                    segs.append({"layer": s0.name, "x1": xa, "y1": ya, "x2": x, "y2": y, "role": "access"})
                    segs.append({"layer": "li1", "x1": xa, "y1": ya, "x2": xa, "y2": ya, "role": "access"})
                    continue
                pi = self.port_info.get((nid, p))
                if pi is not None:
                    minx, miny, maxx, maxy = g.die
                    hw = s0.width * 0.5
                    side = pi["side"]
                    if side == "L":
                        ex, ey, port_xy = minx + hw, y, (minx, y)
                    elif side == "R":
                        ex, ey, port_xy = maxx - hw, y, (maxx, y)
                    elif side == "B":
                        ex, ey, port_xy = x, miny + hw, (x, miny)
                    else:
                        ex, ey, port_xy = x, maxy - hw, (x, maxy)
                    mg = float(g.tech.get("mfg_grid_um") or 0.005)
                    if side in ("L", "B"):
                        ex, ey = math.ceil(ex / mg - 1e-6) * mg, math.ceil(ey / mg - 1e-6) * mg
                    else:
                        ex, ey = math.floor(ex / mg + 1e-6) * mg, math.floor(ey / mg + 1e-6) * mg
                    ex = x if side in ("B", "T") else round(ex, 6)
                    ey = y if side in ("L", "R") else round(ey, 6)
                    segs.append({"layer": s0.name, "x1": ex, "y1": ey, "x2": x, "y2": y, "role": "port"})
                    port_pos[pi["port"]] = (round(port_xy[0], 6), round(port_xy[1], 6))
                    continue
                if key[0].startswith("PORT:"):
                    continue
                rects = _cell_rects(self.design, key[0], "pin", key[1])
                if any(l == s0.name for l, _bb in rects):
                    if not planar.get(n):
                        segs.append({"layer": s0.name, "x1": x, "y1": y, "x2": x, "y2": y, "role": "access"})
                    continue
                segs.append({"layer": "li1", "x1": x, "y1": y, "x2": x, "y2": y, "role": "access"})
                if not planar.get(n) and not any(
                    (a == n or b == n) for a, b in zip(ea, eb)
                ):
                    segs.append({"layer": s0.name, "x1": x, "y1": y, "x2": x, "y2": y, "role": "access"})
            out[net] = _dedupe(segs)
        self.design.meta["port_positions"] = port_pos
        for name, xy in port_pos.items():
            if name in self.design.ports:
                self.design.ports[name]["x"], self.design.ports[name]["y"] = xy
        self.stats["failed_nets"] = failed
        return out


def _dedupe(segs: List[dict]) -> List[dict]:
    seen = set()
    out = []
    for s in segs:
        a = (round(s["x1"], 6), round(s["y1"], 6))
        b = (round(s["x2"], 6), round(s["y2"], 6))
        key = (s["layer"],) + (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _routable_nets(design: DesignObject) -> List[str]:
    out = []
    for net, ninfo in design.nets.items():
        pins = ninfo.get("pins") or []
        if len(pins) >= 2:
            out.append(net)
    return out


def _publish_meta(design: DesignObject, job: _Job) -> None:
    st = job.stats
    design.meta["detail_route"] = {k: v for k, v in st.items() if k not in ("conflict_nets",)}
    design.meta["detail_route"]["conflict_net_count"] = len(st.get("conflict_nets") or [])
    design.meta["routing_fallbacks"] = list(st.get("failed_nets") or [])
    design.meta["routing_overflow_total"] = int(st.get("conflict_nodes") or 0)
    design.meta["routing_overflow_h"] = 0
    design.meta["routing_overflow_v"] = 0
    design.meta["routing_repair_passes"] = max(0, len(st.get("conflict_history") or []) - 1)


class DetailedRouter(RoutingAlgorithm):
    """Track-grid detailed router (default ``routing`` algorithm)."""

    def execute(self, design: DesignObject, config: Dict[str, Any]) -> Dict[str, Any]:
        if not design.meta.get("port_positions"):
            assign_port_positions(design)
        nets = _routable_nets(design)
        job = _Job(design, config, nets, fixed={})
        routing = job.run()
        _publish_meta(design, job)
        return routing


def route_nets(design: DesignObject, config: Dict[str, Any], nets: Iterable[str],
               force_python: bool = False, window: Optional[BBox] = None) -> Dict[str, List[dict]]:
    """Incremental (ECO) detailed routing.

    Re-routes only ``nets``; every other net keeps its geometry and is treated
    as a fixed obstacle. Nets that no longer exist are dropped. Updates and
    returns ``design.routing``.
    """
    if not design.meta.get("port_positions"):
        assign_port_positions(design)
    want = [n for n in dict.fromkeys(str(n) for n in nets) if n in design.nets]
    routing = {n: s for n, s in (design.routing or {}).items() if n in design.nets}
    fixed = {n: s for n, s in routing.items() if n not in set(want)}
    targets = [n for n in want if len(design.nets[n].get("pins") or []) >= 2]
    job = _Job(design, config, targets, fixed=fixed, force_python=force_python, window=window)
    new = job.run()
    for n in want:
        routing.pop(n, None)
    routing.update(new)
    design.routing = routing
    _publish_meta(design, job)
    return routing


def _net_bbox(design: DesignObject, net: str) -> Optional[BBox]:
    from pnr_tool.algorithms.pins import instance_pin_xy

    xs: List[float] = []
    ys: List[float] = []
    for seg in (design.routing or {}).get(net) or []:
        xs += [float(seg["x1"]), float(seg["x2"])]
        ys += [float(seg["y1"]), float(seg["y2"])]
    for inst, pin in (design.nets.get(net) or {}).get("pins") or []:
        xy = instance_pin_xy(design, str(inst), str(pin))
        if xy is not None:
            xs.append(xy[0])
            ys.append(xy[1])
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _nets_near(design: DesignObject, spots: List[BBox], r: float) -> Set[str]:
    out: Set[str] = set()
    boxes = [(b[0] - r, b[1] - r, b[2] + r, b[3] + r) for b in spots]
    for net, segs in (design.routing or {}).items():
        for seg in segs:
            x0, x1 = sorted((float(seg["x1"]), float(seg["x2"])))
            y0, y1 = sorted((float(seg["y1"]), float(seg["y2"])))
            if any(x1 >= b[0] and x0 <= b[2] and y1 >= b[1] and y0 <= b[3] for b in boxes):
                out.add(net)
                break
    return {n for n in out if n in design.nets and len(design.nets[n].get("pins") or []) >= 2}


def repair_drc(design: DesignObject, config: Dict[str, Any], max_passes: Optional[int] = None) -> Dict[str, Any]:
    """Final DRC repair (ECO clean-up, Innovus ``ecoRoute -fix_drc`` analogue).

    Runs the DRC checker, groups the violations into clusters of nets that
    hit each other, and rips up and re-routes each cluster inside a window
    around it with every other wire fixed. Keeps the best routing seen and
    stops when clean or when a pass no longer helps. Returns a summary; the
    last DRC result is kept in ``summary["drc"]`` so the caller can reuse it.
    """
    from pnr_tool.checkers.drc import run_drc

    dcfg = _dcfg(config)
    passes = int(dcfg.get("repair_passes", 4) if max_passes is None else max_passes)
    margin = float(dcfg.get("repair_margin_um", 3.0))
    neigh_r = float(dcfg.get("repair_neighbour_um", 1.5))
    meta_keep = dict(design.meta.get("detail_route") or {})
    fb_keep = list(design.meta.get("routing_fallbacks") or [])
    ovf_keep = design.meta.get("routing_overflow_total")
    rcfg = dict(config)
    rcfg["routing"] = dict(config.get("routing") or {})
    rcfg["routing"]["detail"] = dict(dcfg, verbose=False)

    def nets_of(v: dict) -> List[str]:
        return [str(v[k]) for k in ("net_a", "net_b", "net") if v.get(k) and str(v[k]) in design.nets]

    dc = dict(config)
    dc["drc"] = dict(config.get("drc") or {})
    dc["drc"]["max_report"] = max(int(dc["drc"].get("max_report", 200)), 100000)
    summary: Dict[str, Any] = {"passes": 0, "history": []}
    _PAD_CACHE.clear()
    _BOX_CACHE.clear()
    drc = run_drc(design, dc)
    best = (int(drc.get("violation_count_all", 0)), dict(design.routing or {}), drc)
    summary["history"].append(best[0])
    stall = 0
    for _p in range(passes):
        viols = drc.get("violations") or []
        if not viols or best[0] == 0:
            break
        if len(viols) < int(drc.get("violation_count_all", 0)):
            break  # report truncated: too many to repair locally
        # clusters: union-find over nets that violate against each other
        parent: Dict[str, str] = {}

        def find(a: str) -> str:
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for v in viols:
            ns = nets_of(v)
            for n in ns:
                find(n)
            for a, b in zip(ns, ns[1:]):
                parent[find(a)] = find(b)
        groups: Dict[str, List[str]] = defaultdict(list)
        for n in parent:
            groups[find(n)].append(n)
        spots: Dict[str, List[BBox]] = defaultdict(list)
        for v in viols:
            ns = nets_of(v)
            if not ns:
                continue
            for key in ("bbox_a", "bbox_b", "segment", "bbox"):
                bb = v.get(key)
                if bb and len(bb) == 4:
                    spots[find(ns[0])].append(tuple(float(c) for c in bb))
        if not groups:
            break
        summary["passes"] += 1
        tries = int(dcfg.get("repair_orders", 6))
        todo = dict(groups)
        for esc in range(int(dcfg.get("repair_escalations", 3))):
            # escalate clusters the router could not clear: more room, and the
            # wires walling in the conflict spots are ripped up too
            left: Dict[str, List[str]] = {}
            for root, members in todo.items():
                mem = set(members)
                if esc > 0 and spots.get(root):
                    mem |= _nets_near(design, spots[root], neigh_r * esc)
                boxes = [b for b in (_net_bbox(design, n) for n in mem) if b is not None]
                if not boxes:
                    continue
                m = margin * (1 + esc + stall)
                win = (min(b[0] for b in boxes) - m, min(b[1] for b in boxes) - m,
                       max(b[2] for b in boxes) + m, max(b[3] for b in boxes) + m)
                rcfg["routing"]["detail"]["order_seeds"] = [0] + [1000 * (_p + 1) + 100 * esc + t for t in range(1, tries)]
                try:
                    route_nets(design, rcfg, sorted(mem), window=win)
                except Exception as exc:  # pragma: no cover - defensive
                    summary.setdefault("errors", []).append(repr(exc))
                    continue
                st = design.meta.get("detail_route") or {}
                if (int(st.get("conflict_net_count", 0)) or design.meta.get("routing_fallbacks")
                        or st.get("no_access_pins")):
                    left[root] = members
            summary["escalations"] = summary.get("escalations", 0) + (1 if esc else 0)
            todo = left
            if not todo:
                break
        drc = run_drc(design, dc)
        cnt = int(drc.get("violation_count_all", 0))
        summary["history"].append(cnt)
        if cnt < best[0]:
            best = (cnt, dict(design.routing), drc)
            stall = 0
        else:
            design.routing = dict(best[1])
            drc = best[2]
            stall += 1
            if stall >= 3:
                break
    _PAD_CACHE.clear()
    _BOX_CACHE.clear()
    design.routing = dict(best[1])
    design.meta["detail_route"] = meta_keep
    still_open = {str(v.get("net")) for v in (best[2].get("violations") or []) if v.get("type") == "open"}
    design.meta["routing_fallbacks"] = [n for n in fb_keep if n in still_open]
    if ovf_keep is not None:
        design.meta["routing_overflow_total"] = ovf_keep
    design.meta["detail_route"]["repair"] = {k: v for k, v in summary.items()}
    summary["drc"] = best[2]
    summary["violations"] = best[0]
    return summary
