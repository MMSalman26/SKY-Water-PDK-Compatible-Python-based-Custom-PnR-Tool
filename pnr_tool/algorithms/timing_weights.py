"""Fast placement-time timing model for timing-driven net weighting.

Global placement cannot afford the signoff STA every few iterations, so this
module builds a light model once (RePlAce / DREAMPlace-TD style):

* every cell output gets a linear delay model ``d = d0 + R * C_load`` fitted
  from its liberty NLDM table (worst arc, worst of rise/fall, nominal slew);
* a net's load is its pin capacitance plus wire capacitance from the current
  HPWL, and its wire delay is the lumped Elmore ``r L (c L / 2 + C_pins)``;
* arrivals propagate forward from primary inputs and flop outputs, required
  times backward from flop inputs and primary outputs.

Slack is measured against the longest path, not the clock period, so a design
with a loose clock still gets its longest paths pulled together. Each net's
criticality is ``1 - slack / D_max`` (1 on the critical path).
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pnr_tool.design.object import DesignObject
from pnr_tool.pdk.lib_parser import lookup_cell_delay
from pnr_tool.pdk.tech import layer_rc_per_um

_LAUNCH_PINS = {"CLK", "CK", "GATE", "GATE_N", "CLK_N"}


def _fit_output(cell: Dict[str, Any], out_pin: str, slew: float = 0.1) -> Tuple[float, float]:
    """Return (d0 ns, R ns/pF) over all arcs into ``out_pin`` (worst of rise/fall)."""
    pin = (cell.get("pins") or {}).get(out_pin) or {}
    rel = sorted({str(a.get("related_pin")) for a in pin.get("timing_arcs") or [] if a.get("related_pin")})
    if not rel:
        return 0.05, 2.0
    l0, l1 = 0.002, 0.05
    best0, best_r = 0.0, 0.0
    for r in rel:
        for sense in ("rise", "fall"):
            d0, _ = lookup_cell_delay(cell, r, out_pin, slew, l0, sense)
            d1, _ = lookup_cell_delay(cell, r, out_pin, slew, l1, sense)
            res = max((d1 - d0) / (l1 - l0), 0.0)
            best0 = max(best0, d0 - res * l0)
            best_r = max(best_r, res)
    return max(best0, 0.0), best_r


class PlacementTimer:
    """Arrival/required propagation on a cell-level graph with HPWL wire loads."""

    def __init__(self, design: DesignObject, cell_index: Dict[str, int], wire_layer: str = "met2") -> None:
        lib = design.library.get("cells", {})
        r_um, c_um = layer_rc_per_um(design.tech or {}, wire_layer)
        self.r_um = float(r_um)  # ohm / um
        self.c_um = float(c_um) * 1e12  # pF / um
        self.cell_index = cell_index
        n = len(cell_index)
        self.n = n
        seq = np.zeros(n, dtype=bool)
        d0 = np.zeros(n)
        rdrv = np.zeros(n)
        for name, i in cell_index.items():
            info = design.cells.get(name) or {}
            cell = lib.get(info.get("cell_type", ""), {})
            seq[i] = bool(cell.get("is_sequential"))
            outs = [p for p, pi in (cell.get("pins") or {}).items() if pi.get("direction") == "output"]
            for o in outs:
                a, b = _fit_output(cell, o)
                d0[i] = max(d0[i], a)
                rdrv[i] = max(rdrv[i], b)
        self.seq = seq
        self.d0 = d0
        self.rdrv = rdrv * 1e3 / 1e3  # ns per pF

        # nets: driver cell (or -1 for a port), sink cells, pin capacitance
        self.net_names: List[str] = []
        drv: List[int] = []
        caps: List[float] = []
        members: List[List[int]] = []  # movable cells on the net (for HPWL)
        ports: List[List[str]] = []
        endpoint_net = np.zeros(0)
        sinks_comb: List[List[int]] = []
        sinks_end: List[int] = []  # count of endpoint sinks per net (flop D / PO)
        for net, ninfo in design.nets.items():
            d = ninfo.get("driver")
            if not d:
                continue
            d_inst = str(d[0])
            if d_inst.startswith("PORT:"):
                di = -1
            elif d_inst in cell_index:
                di = cell_index[d_inst]
            else:
                continue
            cap = 0.0
            mem: List[int] = []
            prt: List[str] = []
            comb: List[int] = []
            ends = 0
            for inst, pin in ninfo.get("pins", []):
                inst = str(inst)
                if (inst, pin) == (d_inst, d[1]):
                    if di >= 0:
                        mem.append(di)
                    else:
                        prt.append(inst.split(":", 1)[1])
                    continue
                if inst.startswith("PORT:"):
                    prt.append(inst.split(":", 1)[1])
                    cap += 0.005
                    ends += 1
                    continue
                si = cell_index.get(inst)
                if si is None:
                    continue
                cell = lib.get((design.cells.get(inst) or {}).get("cell_type", ""), {})
                pinfo = (cell.get("pins") or {}).get(pin) or {}
                cap += float(pinfo.get("capacitance") or 0.002)
                mem.append(si)
                if seq[si]:
                    if pin.upper() not in _LAUNCH_PINS and not pinfo.get("is_clock"):
                        ends += 1
                else:
                    comb.append(si)
            if not comb and not ends:
                continue
            self.net_names.append(net)
            drv.append(di)
            caps.append(cap)
            members.append(mem)
            ports.append(prt)
            sinks_comb.append(comb)
            sinks_end.append(ends)
        self.drv = np.asarray(drv, dtype=np.intp)
        self.pin_cap = np.asarray(caps)
        self.members = members
        self.ports = ports
        self.sinks_comb = sinks_comb
        self.has_end = np.asarray(sinks_end) > 0
        m = len(self.net_names)
        # flattened membership for vectorized HPWL
        flat_c, flat_n = [], []
        for k, mm in enumerate(members):
            flat_c.extend(mm)
            flat_n.extend([k] * len(mm))
        self.flat_c = np.asarray(flat_c, dtype=np.intp)
        self.flat_n = np.asarray(flat_n, dtype=np.intp)
        port_xy = design.meta.get("port_positions") or {}
        pxmin = np.full(m, np.inf)
        pxmax = np.full(m, -np.inf)
        pymin = np.full(m, np.inf)
        pymax = np.full(m, -np.inf)
        for k, prt in enumerate(ports):
            for p in prt:
                pos = port_xy.get(p)
                if pos is None:
                    continue
                pxmin[k] = min(pxmin[k], pos[0])
                pxmax[k] = max(pxmax[k], pos[0])
                pymin[k] = min(pymin[k], pos[1])
                pymax[k] = max(pymax[k], pos[1])
        self.port_box = (pxmin, pxmax, pymin, pymax)

        # cell -> nets it drives (its output nets) and input nets
        out_nets: List[List[int]] = [[] for _ in range(n)]
        in_nets: List[List[int]] = [[] for _ in range(n)]
        for k in range(m):
            if self.drv[k] >= 0:
                out_nets[int(self.drv[k])].append(k)
            for s in sinks_comb[k]:
                in_nets[s].append(k)
        self.out_nets = out_nets
        self.in_nets = in_nets
        # topological order of combinational cells (flops are sources)
        indeg = np.zeros(n, dtype=np.intp)
        for i in range(n):
            if not seq[i]:
                indeg[i] = sum(1 for k in in_nets[i] if self.drv[k] >= 0 and not seq[int(self.drv[k])])
        order: List[int] = [i for i in range(n) if seq[i] or indeg[i] == 0]
        q = deque(order)
        seen = np.zeros(n, dtype=bool)
        seen[order] = True
        topo: List[int] = []
        while q:
            i = q.popleft()
            topo.append(i)
            for k in out_nets[i]:
                for s in sinks_comb[k]:
                    if seq[s] or seen[s]:
                        continue
                    indeg[s] -= 1
                    if indeg[s] <= 0:
                        seen[s] = True
                        q.append(s)
        # cells left in a combinational loop go last (arbitrary order)
        if len(topo) < n:
            topo.extend(int(i) for i in np.flatnonzero(~seen))
        self.topo = topo

    def net_hpwl(self, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
        m = len(self.net_names)
        xmin, xmax, ymin, ymax = (a.copy() for a in self.port_box)
        if len(self.flat_c):
            np.minimum.at(xmin, self.flat_n, cx[self.flat_c])
            np.maximum.at(xmax, self.flat_n, cx[self.flat_c])
            np.minimum.at(ymin, self.flat_n, cy[self.flat_c])
            np.maximum.at(ymax, self.flat_n, cy[self.flat_c])
        hp = (xmax - xmin) + (ymax - ymin)
        hp[~np.isfinite(hp)] = 0.0
        return np.maximum(hp, 0.0) if m else np.zeros(0)

    def criticality(self, cx: np.ndarray, cy: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Per-net criticality in [0, 1] (aligned with ``net_names``)."""
        m = len(self.net_names)
        if m == 0:
            return np.zeros(0), {"dmax_ns": 0.0}
        L = self.net_hpwl(cx, cy)
        cw = self.c_um * L
        load = self.pin_cap + cw
        wire = self.r_um * L * (cw / 2 + self.pin_cap) * 1e-3  # ohm*pF = ps -> ns
        drv = self.drv
        n = self.n
        # cell delay at its total output load
        cell_load = np.zeros(n)
        has_drv = drv >= 0
        np.add.at(cell_load, drv[has_drv], load[has_drv])
        cdel = self.d0 + self.rdrv * cell_load
        at_out = np.zeros(n)
        at_net = np.zeros(m)
        in_nets = self.in_nets
        out_nets = self.out_nets
        seq = self.seq
        # forward
        at_net_l = at_net  # alias
        for i in self.topo:
            if seq[i]:
                a = cdel[i]
            else:
                a = 0.0
                for k in in_nets[i]:
                    v = at_net_l[k] + wire[k]
                    if v > a:
                        a = v
                a += cdel[i]
            at_out[i] = a
            for k in out_nets[i]:
                at_net_l[k] = a
        arr_end = np.where(self.has_end, at_net + wire, 0.0)
        dmax = float(max(np.max(arr_end) if m else 0.0, 1e-6))
        # backward required times
        rt_out = np.full(n, np.inf)
        rt_net = np.where(self.has_end, dmax - wire, np.inf)
        sinks_comb = self.sinks_comb
        for i in reversed(self.topo):
            r = np.inf
            for k in out_nets[i]:
                v = rt_net[k]
                if v < r:
                    r = v
            rt_out[i] = r
            if seq[i] or r == np.inf:
                continue
            req_in = r - cdel[i]
            for k in in_nets[i]:
                v = req_in - wire[k]
                if v < rt_net[k]:
                    rt_net[k] = v
        slack = rt_net - at_net
        slack[~np.isfinite(slack)] = dmax
        crit = np.clip(1.0 - slack / dmax, 0.0, 1.0)
        return crit, {"dmax_ns": round(dmax, 4)}


def criticality_weights(crit: np.ndarray, strength: float, exponent: float = 4.0, floor: float = 0.0) -> np.ndarray:
    """Map criticality to a multiplicative net weight ``1 + strength * c^exponent``."""
    c = np.clip(crit - floor, 0.0, None) / max(1.0 - floor, 1e-9)
    return 1.0 + strength * c ** exponent
