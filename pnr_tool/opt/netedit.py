"""Netlist + placement edits for the optimizer (resize, insert, remove), kept legal.

Every edit keeps ``design.cells``, ``design.nets`` (pins, driver) and
``design.instances`` consistent, places new or grown cells on free sites
(decap cells count as free space and are removed when something needs their
sites), and records which nets changed so the timer can re-extract them and
the router can re-route them.
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pnr_tool.algorithms.rows import orientation_for_y
from pnr_tool.design.object import DesignObject
from pnr_tool.opt.cells import CellLib

_EPS = 1e-6


class Rows:
    """Per-row occupancy with removable (decap) cells."""

    def __init__(self, design: DesignObject, row_h: float, site: float) -> None:
        minx, miny, maxx, maxy = (float(v) for v in design.die_area)
        self.minx, self.miny, self.maxx, self.maxy = minx, miny, maxx, maxy
        self.row_h = row_h
        self.site = site
        self.nrows = max(1, int(round((maxy - miny) / row_h)))
        self.rows: List[List[Tuple[float, float, str]]] = [[] for _ in range(self.nrows)]
        self.soft: Set[str] = set()
        self.where: Dict[str, Tuple[int, float, float]] = {}
        for name, inst in design.instances.items():
            w = float(inst.get("width", 0.0))
            if w <= 0:
                continue
            self._insert(name, self.row_of(float(inst["y"])), float(inst["x"]), w)
            if inst.get("physical") == "decap" or (design.cells.get(name, {}).get("physical") == "decap"):
                self.soft.add(name)

    def row_of(self, y: float) -> int:
        return max(0, min(self.nrows - 1, int(round((y - self.miny) / self.row_h))))

    def row_y(self, r: int) -> float:
        return self.miny + r * self.row_h

    def _insert(self, name: str, r: int, x: float, w: float) -> None:
        row = self.rows[r]
        bisect.insort(row, (x, x + w, name))
        self.where[name] = (r, x, x + w)

    def remove(self, name: str) -> None:
        loc = self.where.pop(name, None)
        if loc is None:
            return
        r, x0, x1 = loc
        row = self.rows[r]
        i = bisect.bisect_left(row, (x0, x1, name))
        if i < len(row) and row[i][2] == name:
            row.pop(i)
        else:  # fall back to scan
            for j, t in enumerate(row):
                if t[2] == name:
                    row.pop(j)
                    break
        self.soft.discard(name)

    def add(self, name: str, x: float, y: float, w: float) -> None:
        self._insert(name, self.row_of(y), x, w)

    def _snap_up(self, x: float) -> float:
        return self.minx + math.ceil((x - self.minx) / self.site - _EPS) * self.site

    def _snap_down(self, x: float) -> float:
        return self.minx + math.floor((x - self.minx) / self.site + _EPS) * self.site

    def blockers(self, r: int, x0: float, x1: float, ignore: Optional[str] = None) -> List[str]:
        row = self.rows[r]
        i = bisect.bisect_left(row, (x0 - 50.0, -1e18, ""))
        out = []
        while i < len(row) and row[i][0] < x1 - _EPS:
            a, b, n = row[i]
            if b > x0 + _EPS and n != ignore:
                out.append(n)
            i += 1
        return out

    def hard_free(self, r: int, x0: float, x1: float, ignore: Optional[str] = None) -> bool:
        if x0 < self.minx - _EPS or x1 > self.maxx + _EPS:
            return False
        return all(n in self.soft for n in self.blockers(r, x0, x1, ignore))

    def best_in_row(self, r: int, w: float, tx: float, ignore: Optional[str] = None) -> Optional[float]:
        """Closest site-aligned x in row ``r`` where ``w`` fits over hard cells."""
        hard = [(a, b) for a, b, n in self.rows[r] if n not in self.soft and n != ignore]
        best: Optional[float] = None
        cursor = self.minx
        tx = min(max(tx, self.minx), self.maxx - w)
        for i in range(len(hard) + 1):
            gap_end = hard[i][0] if i < len(hard) else self.maxx
            lo = self._snap_up(cursor)
            hi = self._snap_down(gap_end - w)
            if hi >= lo - _EPS:
                cand = min(max(self.minx + round((tx - self.minx) / self.site) * self.site, lo), hi)
                if best is None or abs(cand - tx) < abs(best - tx):
                    best = cand
            if best is not None and cursor - tx >= abs(best - tx):
                break
            if i < len(hard):
                cursor = max(cursor, hard[i][1])
        return best

    def find_slot(self, w: float, tx: float, ty: float, ignore: Optional[str] = None,
                  max_rows: Optional[int] = None) -> Optional[Tuple[float, int]]:
        r0 = self.row_of(ty)
        best: Optional[Tuple[float, float, int]] = None
        limit = self.nrows if max_rows is None else max_rows
        for dr in range(0, limit):
            if best is not None and dr * self.row_h >= best[0]:
                break
            for r in ((r0,) if dr == 0 else (r0 - dr, r0 + dr)):
                if r < 0 or r >= self.nrows:
                    continue
                x = self.best_in_row(r, w, tx, ignore)
                if x is None:
                    continue
                cost = abs(x - tx) + abs(self.row_y(r) - ty)
                if best is None or cost < best[0]:
                    best = (cost, x, r)
        if best is None:
            return None
        return best[1], best[2]


class Editor:
    def __init__(self, design: DesignObject, config: Dict[str, Any], lib: Optional[CellLib] = None) -> None:
        self.d = design
        self.config = config
        self.lib = lib or CellLib(design.library)
        pcfg = config.get("placement", {}) or {}
        self.row_h = float(pcfg.get("row_height_um", design.tech.get("site_height_um", 2.72)))
        self.site = float(design.tech.get("site_width_um", 0.46))
        self.rows = Rows(design, self.row_h, self.site)
        self.changed_nets: Set[str] = set()
        self.pending: Set[str] = set()
        self.rerouted: Set[str] = set()
        self.removed_decaps = 0
        self.stats: Dict[str, int] = {}
        meta = design.meta.setdefault("opt", {})
        self._counter = int(meta.get("counter", 0))
        self.unplaced = 0

    # ----------------------------------------------------------------- names
    def new_name(self, prefix: str) -> str:
        while True:
            self._counter += 1
            name = f"{prefix}_{self._counter}"
            if name not in self.d.cells and name not in self.d.nets:
                self.d.meta.setdefault("opt", {})["counter"] = self._counter
                return name

    def bump(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n

    # ------------------------------------------------------------- netlist
    def _touch(self, net: Optional[str]) -> None:
        if net:
            self.changed_nets.add(net)
            self.pending.add(net)
            if self.d.routing.pop(net, None) is not None:
                self.rerouted.add(net)

    def flush(self) -> Set[str]:
        """Nets touched since the last flush (for timer invalidation)."""
        out = self.pending
        self.pending = set()
        return out

    def nets_of(self, inst: str) -> List[str]:
        return [n for n in (self.d.cells.get(inst, {}).get("pins") or {}).values() if n]

    def connect(self, inst: str, pin: str, net: str) -> None:
        d = self.d
        old = d.cells[inst]["pins"].get(pin)
        if old == net:
            return
        if old is not None:
            self.disconnect(inst, pin)
        d.cells[inst]["pins"][pin] = net
        ninfo = d.nets.setdefault(net, {"pins": [], "drivers": [], "driver": None})
        if (inst, pin) not in ninfo["pins"]:
            ninfo["pins"].append((inst, pin))
        self._refresh_driver(net)
        self._touch(net)

    def disconnect(self, inst: str, pin: str) -> None:
        d = self.d
        net = d.cells[inst]["pins"].pop(pin, None)
        if net is None or net not in d.nets:
            return
        ninfo = d.nets[net]
        ninfo["pins"] = [p for p in ninfo["pins"] if tuple(p) != (inst, pin)]
        self._refresh_driver(net)
        self._touch(net)

    def _refresh_driver(self, net: str) -> None:
        d = self.d
        ninfo = d.nets.get(net)
        if ninfo is None:
            return
        drivers = []
        for inst, pin in ninfo.get("pins", []):
            if inst.startswith("PORT:"):
                if (d.ports.get(inst.split(":", 1)[1]) or {}).get("direction", "input") == "input":
                    drivers.append((inst, pin))
                continue
            ct = d.cells.get(inst, {}).get("cell_type", "")
            pinfo = d.library.get("cells", {}).get(ct, {}).get("pins", {}).get(pin, {})
            if pinfo.get("direction") in ("output", "inout"):
                drivers.append((inst, pin))
        ninfo["drivers"] = drivers
        ninfo["driver"] = drivers[0] if drivers else None

    def delete_net_if_empty(self, net: str) -> None:
        ninfo = self.d.nets.get(net)
        if ninfo is not None and not ninfo.get("pins") and net not in self.d.ports:
            del self.d.nets[net]
            self.d.routing.pop(net, None)
            self.changed_nets.add(net)

    # ------------------------------------------------------------ physical
    def _place(self, name: str, w: float, tx: float, ty: float) -> bool:
        """Put ``name`` (width ``w``) on the nearest free sites, evicting decaps."""
        slot = self.rows.find_slot(w, tx - w / 2, ty - self.row_h / 2, ignore=name)
        inst = self.d.instances.get(name)
        if slot is None:
            self.unplaced += 1
            x = min(max(tx - w / 2, self.rows.minx), self.rows.maxx - w)
            r = self.rows.row_of(ty - self.row_h / 2)
            x = self.rows._snap_down(x)
        else:
            x, r = slot
            for b in self.rows.blockers(r, x, x + w, ignore=name):
                if b in self.rows.soft:
                    self._remove_decap(b)
        y = self.rows.row_y(r)
        self.rows.remove(name)
        self.rows.add(name, x, y, w)
        if inst is None:
            inst = self.d.instances[name] = {"is_fixed": False}
        inst.update({
            "x": float(x),
            "y": float(y),
            "width": float(w),
            "height": float(self.row_h),
            "orientation": orientation_for_y(y, self.rows.miny, self.row_h),
        })
        for n in self.nets_of(name):
            self._touch(n)
        return slot is not None

    def _remove_decap(self, name: str) -> None:
        self.rows.remove(name)
        self.d.instances.pop(name, None)
        self.d.cells.pop(name, None)
        self.removed_decaps += 1

    def center(self, inst: str) -> Tuple[float, float]:
        i = self.d.instances[inst]
        return float(i["x"]) + 0.5 * float(i.get("width", 0.0)), float(i["y"]) + 0.5 * float(i.get("height", self.row_h))

    # ---------------------------------------------------------------- edits
    def resize(self, inst: str, new_type: str) -> bool:
        d = self.d
        info = d.cells[inst]
        old_type = info["cell_type"]
        if new_type == old_type:
            return False
        new_w = self.lib.width(new_type)
        pl = d.instances.get(inst)
        info["cell_type"] = new_type
        for n in self.nets_of(inst):
            self._touch(n)
        if pl is None:
            return True
        x, y = float(pl["x"]), float(pl["y"])
        old_w = float(pl.get("width", new_w))
        r = self.rows.row_of(y)
        if new_w <= old_w + _EPS:
            self.rows.remove(inst)
            self.rows.add(inst, x, y, new_w)
            pl["width"] = new_w
            return True
        # grow in place, else shift left by up to the growth, else move
        grow = new_w - old_w
        steps = int(round(grow / self.site))
        for k in range(0, steps + 1):
            x2 = x - k * self.site
            if self.rows.hard_free(r, x2, x2 + new_w, ignore=inst):
                for b in self.rows.blockers(r, x2, x2 + new_w, ignore=inst):
                    self._remove_decap(b)
                self.rows.remove(inst)
                self.rows.add(inst, x2, y, new_w)
                pl["x"] = x2
                pl["width"] = new_w
                return True
        cx, cy = x + old_w / 2, y + self.row_h / 2
        self._place(inst, new_w, cx, cy)
        self.bump("moved_for_resize")
        return True

    def add_cell(self, ctype: str, pins: Dict[str, str], at: Tuple[float, float], prefix: str = "opt") -> str:
        name = self.new_name(prefix)
        self.d.cells[name] = {"cell_type": ctype, "pins": {}}
        for p, n in pins.items():
            self.connect(name, p, n)
        self._place(name, self.lib.width(ctype), at[0], at[1])
        return name

    def remove_cell(self, inst: str) -> None:
        d = self.d
        for p in list((d.cells.get(inst, {}).get("pins") or {}).keys()):
            self.disconnect(inst, p)
        self.rows.remove(inst)
        d.cells.pop(inst, None)
        d.instances.pop(inst, None)

    def insert_buffer(
        self,
        net: str,
        sinks: List[Tuple[str, str]],
        buf_type: str,
        at: Tuple[float, float],
        prefix: str = "opt_buf",
    ) -> Tuple[str, str]:
        """Drive ``sinks`` of ``net`` through a new buffer; returns (buffer, new net)."""
        lib_cell = self.d.library["cells"][buf_type]
        from pnr_tool.opt.cells import signal_inputs, signal_outputs

        a = signal_inputs(lib_cell)[0]
        x = signal_outputs(lib_cell)[0]
        new_net = self.new_name(f"{prefix}_net")
        self.d.nets[new_net] = {"pins": [], "drivers": [], "driver": None}
        buf = self.add_cell(buf_type, {a: net}, at, prefix=prefix)
        self.connect(buf, x, new_net)
        for si, sp in sinks:
            if si.startswith("PORT:"):
                ninfo = self.d.nets[net]
                ninfo["pins"] = [p for p in ninfo["pins"] if tuple(p) != (si, sp)]
                self.d.nets[new_net]["pins"].append((si, sp))
                self._touch(net)
                self._touch(new_net)
                port = si.split(":", 1)[1]
                if port in self.d.ports:
                    self.d.ports[port]["net"] = new_net
            else:
                self.connect(si, sp, new_net)
        return buf, new_net

    def finish(self) -> Set[str]:
        """Drop stale routes of changed nets; returns the changed set."""
        for n in self.changed_nets:
            self.d.routing.pop(n, None)
        return set(self.changed_nets)
