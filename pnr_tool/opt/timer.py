"""Timer for the optimizer: arrivals, required times, slack, slew and load per pin.

It follows ``checkers/sta.py`` (dual corner NLDM: setup on ss / hold on ff,
rise/fall propagation, Ceff, rc_min/rc_max interconnect scaling, propagated
clock latency and CRPR) so that what the optimizer fixes is what signoff STA
reports. On top of that it computes required times backwards, which the signoff
STA does not need but sizing and buffering do.

Net parasitics are cached per net. Routed nets use the signoff tree-Elmore
extraction; unrouted nets (before routing, or nets an edit just changed) use a
rectilinear minimum spanning tree over the pins as the route estimate.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pnr_tool.checkers import sta as _sta
from pnr_tool.checkers.sdc import (
    is_false_path,
    load_sdc,
    multicycle_offset,
    port_input_delay_ns,
    port_output_delay_ns,
    with_default_io_delays,
)
from pnr_tool.design.object import DesignObject
from pnr_tool.opt.cells import CellLib
from pnr_tool.pdk.lib_parser import (
    async_constraint_pins,
    interpolate_nldm,
    lookup_cell_delay,
    lookup_setup_hold,
    related_pins_for_output,
)
from pnr_tool.pdk.tech import layer_rc_per_um

PinKey = Tuple[str, str]
INF = float("inf")
_LAUNCH = frozenset({"Q", "QN", "Q_N"})


_ARC_MEMO: Dict[Tuple[int, str, str], Tuple[Any, list]] = {}
_SKIP_TT = ("recovery", "removal", "min_pulse", "preset", "clear")


def _arc_tables(cell: dict, rp: str, op: str) -> list:
    """Delay arcs rp->op of ``cell`` as (cell_rise, cell_fall, rise_tr, fall_tr) tuples (memoized)."""
    key = (id(cell), rp, op)
    ent = _ARC_MEMO.get(key)
    if ent is not None and ent[0] is cell:
        return ent[1]
    out = []
    for arc in (cell.get("pins", {}).get(op, {}) or {}).get("timing_arcs", []):
        if arc.get("related_pin") != rp:
            continue
        tt = str(arc.get("timing_type", "combinational")).lower()
        if "constraint" in tt or tt.startswith("setup") or tt.startswith("hold"):
            continue
        if any(x in tt for x in _SKIP_TT):
            continue
        out.append((arc.get("cell_rise"), arc.get("cell_fall"), arc.get("rise_transition"), arc.get("fall_transition")))
    _ARC_MEMO[key] = (cell, out)
    return out


def delay_pair(cell: dict, rp: str, op: str, slew: float, load: float) -> Tuple[float, float, float, float]:
    """Same result as ``sta._lookup_delay_pair`` (worst arc per edge), faster."""
    arcs = _arc_tables(cell, rp, op)
    br = bf = None
    for dr_t, df_t, sr_t, sf_t in arcs:
        if dr_t:
            d = interpolate_nldm(dr_t, slew, load)
            if br is None or d > br[0]:
                br = (d, interpolate_nldm(sr_t, slew, load) if sr_t else slew)
        if df_t:
            d = interpolate_nldm(df_t, slew, load)
            if bf is None or d > bf[0]:
                bf = (d, interpolate_nldm(sf_t, slew, load) if sf_t else slew)
    fb = (0.05, max(slew, 0.01))
    br = br or fb
    bf = bf or fb
    return br[0], bf[0], br[1], bf[1]


_CELL_MEMO: Dict[int, Tuple[Any, Dict[str, Any]]] = {}


def _cell_info(cell: dict) -> Dict[str, Any]:
    """Memoized per-cell pin lists, related pins and timing senses."""
    ent = _CELL_MEMO.get(id(cell))
    if ent is not None and ent[0] is cell:
        return ent[1]
    outs = _sta._default_output_pins(cell)
    info = {
        "ins": _sta._default_input_pins(cell),
        "outs": outs,
        "clk": _sta._clock_pin(cell),
        "related": {op: related_pins_for_output(cell, op) for op in outs},
        "sense": {},
    }
    for op in outs:
        for rp in info["related"][op] or info["ins"] or ["A"]:
            info["sense"][(rp, op)] = _sta._timing_sense(cell, rp, op)
    _CELL_MEMO[id(cell)] = (cell, info)
    return info


class NetPar:
    """Electrical view of one net (pF, ohm, ns)."""

    __slots__ = ("load", "c_pin", "c_wire", "r_total", "sd", "ss", "routed", "length")

    def __init__(self, load, c_pin, c_wire, r_total, sd, ss, routed, length=0.0):
        self.load = load
        self.c_pin = c_pin
        self.c_wire = c_wire
        self.r_total = r_total
        self.sd = sd
        self.ss = ss
        self.routed = routed
        self.length = length


class Timer:
    def __init__(
        self,
        design: DesignObject,
        config: Dict[str, Any],
        clock_period_ns: float,
        lib: Optional[CellLib] = None,
    ) -> None:
        self.d = design
        self.config = config
        self.lib = lib or CellLib(design.library)
        sta_cfg = config.get("sta", {}) or {}
        self.sdc = load_sdc(config)
        period = float(clock_period_ns)
        for clk in self.sdc.get("clocks") or []:
            if clk.get("period_ns"):
                period = float(clk["period_ns"])
                break
        self.period = period
        self.sdc = with_default_io_delays(self.sdc, config, period)
        unc = self.sdc.get("uncertainty_ns")
        self.uncertainty = float(unc if unc is not None else sta_cfg.get("uncertainty_ns", 0.05))
        self.setup_fb = float(sta_cfg.get("setup_ns", 0.05))
        self.hold_fb = float(sta_cfg.get("hold_ns", 0.02))
        self.use_ceff = bool(sta_cfg.get("use_ceff", True))
        self.use_crpr = bool(sta_cfg.get("use_crpr", True))
        self.rc_min, self.rc_max = _sta._rc_scales(config)
        ocfg = config.get("opt", {}) or {}
        self.est_layer = str(ocfg.get("estimate_layer", "met2"))
        self.detour = float(ocfg.get("estimate_detour", 1.0))
        self.par: Dict[str, NetPar] = {}
        self.result_valid = False

    # ------------------------------------------------------------ parasitics
    def invalidate(self, nets: Iterable[str]) -> None:
        for n in nets:
            self.par.pop(n, None)
        self.result_valid = False

    def invalidate_all(self) -> None:
        self.par.clear()
        self.result_valid = False

    def _pin_cap(self, inst: str, pin: str) -> float:
        return _sta._pin_cap(self.d, inst, pin)

    def _ensure_par(self) -> None:
        d = self.d
        missing = [n for n in d.nets if n not in self.par]
        if not missing:
            return
        routed = [n for n in missing if d.routing.get(n) and (d.nets[n].get("driver"))]
        rset = set(routed)
        if routed:
            saved = d.nets
            d.nets = {n: saved[n] for n in routed}
            try:
                loads, _e, _ws, sd, ss = _sta._tree_net_electricals(d)
            finally:
                d.nets = saved
            for n in routed:
                ninfo = d.nets[n]
                drv = tuple(ninfo.get("driver") or ())
                c_pin = sum(self._pin_cap(i, p) for i, p in ninfo.get("pins", []) if (i, p) != drv)
                load = float(loads.get(n, c_pin))
                self.par[n] = NetPar(
                    load, c_pin, max(0.0, load - c_pin), _sta._net_r_ohm(d, n),
                    sd.get(n) or {}, ss.get(n) or {}, True,
                )
        for n in missing:
            if n not in rset:
                self.par[n] = self._estimate(n)

    def _estimate(self, net: str) -> NetPar:
        """Rectilinear MST route estimate with tree Elmore per sink."""
        d = self.d
        ninfo = d.nets.get(net, {})
        drv = ninfo.get("driver")
        pins = list(ninfo.get("pins", []) or [])
        sinks = [(i, p) for i, p in pins if not drv or (i, p) != tuple(drv)]
        c_pin = sum(self._pin_cap(i, p) for i, p in sinks)
        if not drv or not sinks:
            return NetPar(c_pin, c_pin, 0.0, 0.0, {}, {}, False)
        r_per, c_per = layer_rc_per_um(d.tech, self.est_layer)
        root = _sta._pin_xy(d, drv[0], drv[1])
        pts: List[Tuple[float, float]] = []
        keys: List[PinKey] = []
        for k in sinks:
            xy = _sta._pin_xy(d, k[0], k[1])
            if xy is None:
                continue
            pts.append(xy)
            keys.append(k)
        if root is None or not pts:
            return NetPar(c_pin, c_pin, 0.0, 0.0, {}, {}, False)
        all_pts = [root] + pts
        parent = _mst_parent(all_pts)
        n = len(all_pts)
        cap = [0.0] * n
        for j, k in enumerate(keys):
            cap[j + 1] = self._pin_cap(k[0], k[1]) * 1e-12
        elen = [0.0] * n
        for v in range(1, n):
            u = parent[v]
            elen[v] = (abs(all_pts[u][0] - all_pts[v][0]) + abs(all_pts[u][1] - all_pts[v][1])) * self.detour
        # children order: process nodes in reverse BFS order for subtree caps
        order = _bfs_order(parent)
        sub = cap[:]
        for v in reversed(order):
            if v == 0:
                continue
            sub[v] += c_per * elen[v]
            sub[parent[v]] += sub[v]
        delay = [0.0] * n
        slew = [0.0] * n
        for v in order:
            if v == 0:
                continue
            u = parent[v]
            r = r_per * elen[v]
            ce = c_per * elen[v]
            down = sub[v] - ce * 0.5
            delay[v] = delay[u] + 0.69 * r * down * 1e9
            ws = 0.69 * r * sub[v] * 1e9 * 0.5
            slew[v] = math.hypot(slew[u], ws)
        length = sum(elen)
        c_wire = c_per * length * 1e12
        sd = {k: delay[j + 1] for j, k in enumerate(keys)}
        ss = {k: slew[j + 1] for j, k in enumerate(keys)}
        return NetPar(c_pin + c_wire, c_pin, c_wire, r_per * length, sd, ss, False, length)

    # ---------------------------------------------------------------- update
    def update(self) -> "Timer":
        d = self.d
        lib = self.lib
        self._ensure_par()
        par = self.par
        lib_cells = d.library.get("cells", {})
        lib_ss, lib_ff = lib.ss, lib.ff
        rc_min, rc_max = self.rc_min, self.rc_max

        loads = {n: p.load for n, p in par.items()}
        sink_delay = {n: p.sd for n, p in par.items()}
        sink_slew = {n: p.ss for n, p in par.items()}
        cts = _sta._cts_timing(d, self.config, loads, sink_delay, sink_slew)
        self.cts = cts
        clk_lat = cts.get("lat") or {}
        clk_slew = cts.get("slew") or {}

        # ---- graph
        launch: Set[str] = set()
        for inst, info in d.cells.items():
            if _sta._is_launch_cell(lib_cells.get(info["cell_type"], {})):
                launch.add(inst)
        self.launch = launch
        succ: Dict[str, Set[str]] = defaultdict(set)
        indeg: Dict[str, int] = {}
        drv_net: Dict[PinKey, str] = {}
        for net, ninfo in d.nets.items():
            drv = ninfo.get("driver")
            if not drv:
                continue
            drv_net.setdefault((drv[0], drv[1]), net)
            di = drv[0]
            if di.startswith("PORT:") or di not in d.cells:
                continue
            for si, sp in ninfo.get("pins", []):
                if si == di or si.startswith("PORT:") or si not in d.cells or si in launch:
                    continue
                if si not in succ[di]:
                    succ[di].add(si)
        timed = [i for i, info in d.cells.items() if info.get("pins")]
        for i in timed:
            indeg[i] = 0
        for u, vs in succ.items():
            for v in vs:
                indeg[v] = indeg.get(v, 0) + 1
        order: List[str] = [i for i in timed if indeg.get(i, 0) == 0]
        head = 0
        while head < len(order):
            u = order[head]
            head += 1
            for v in succ.get(u, ()):
                indeg[v] -= 1
                if indeg[v] == 0:
                    order.append(v)
        if len(order) < len(timed):  # combinational loop: append rest (rare)
            seen = set(order)
            order.extend(i for i in timed if i not in seen)
        self.order = order
        self.drv_net = drv_net

        arr_max: Dict[PinKey, List[float]] = {}
        arr_min: Dict[PinKey, List[float]] = {}
        sl_max: Dict[PinKey, List[float]] = {}
        sl_min: Dict[PinKey, List[float]] = {}
        pred: Dict[PinKey, PinKey] = {}
        arcs: Dict[PinKey, List[Tuple[PinKey, int, int, float]]] = {}
        out_load: Dict[PinKey, float] = {}
        sdc = self.sdc

        def merge(key: PinKey, tmax, tmin, smax, smin, src: PinKey) -> None:
            cm = arr_max.get(key)
            if cm is None:
                arr_max[key] = list(tmax)
                arr_min[key] = list(tmin)
                sl_max[key] = list(smax)
                sl_min[key] = list(smin)
                pred[key] = src
                return
            cn = arr_min[key]
            old = max(cm)
            for r in (0, 1):
                if tmax[r] > cm[r]:
                    cm[r] = tmax[r]
                    sl_max[key][r] = smax[r]
                if tmin[r] < cn[r]:
                    cn[r] = tmin[r]
                    sl_min[key][r] = smin[r]
            if max(cm) > old:
                pred[key] = src

        # primary inputs
        for net, ninfo in d.nets.items():
            drv = ninfo.get("driver")
            if not drv or not str(drv[0]).startswith("PORT:"):
                continue
            pname = str(drv[0]).split(":", 1)[1]
            din = port_input_delay_ns(sdc, pname, 0.0)
            p = par.get(net)
            pk_d = (drv[0], drv[1])
            arr_max[pk_d] = [din, din]
            arr_min[pk_d] = [din, din]
            sl_max[pk_d] = [0.05, 0.05]
            sl_min[pk_d] = [0.05, 0.05]
            for si, sp in ninfo.get("pins", []):
                if si.startswith("PORT:"):
                    continue
                k = (si, sp)
                wd = p.sd.get(k, 0.0) if p else 0.0
                ws = p.ss.get(k, 0.0) if p else 0.0
                s = 0.05 + ws
                merge(k, (din + wd * rc_max,) * 2, (din + wd * rc_min,) * 2, (s, s), (s, s), pk_d)

        for inst in order:
            info = d.cells[inst]
            ctype = info["cell_type"]
            cell = lib_cells.get(ctype, {})
            cmax = lib_ss.get(ctype, cell)
            cmin = lib_ff.get(ctype, cell)
            ci = _cell_info(cell)
            in_pins = ci["ins"]
            out_pins = ci["outs"]
            if not out_pins:
                continue
            is_seq = cell.get("is_sequential", False)
            clk_pin = ci["clk"]
            ipins = info.get("pins", {})
            for op in out_pins:
                net = drv_net.get((inst, op)) or ipins.get(op)
                p = par.get(net) if net else None
                load_raw = p.load if p else 0.01
                in_slew_est = 0.05
                if is_seq and clk_pin:
                    in_slew_est = float(clk_slew.get(inst, 0.05))
                elif in_pins:
                    k0 = (inst, in_pins[0])
                    a0 = arr_max.get(k0)
                    if a0 is not None:
                        in_slew_est = sl_max[k0][0 if a0[0] >= a0[1] else 1]
                if self.use_ceff and p is not None:
                    load = _sta._ceff_pf(p.c_pin, max(0.0, load_raw - p.c_pin), p.r_total, in_slew_est)
                else:
                    load = load_raw
                key_o = (inst, op)
                out_load[key_o] = load_raw
                omax = [-INF, -INF]
                omin = [INF, INF]
                osmax = [0.05, 0.05]
                osmin = [0.05, 0.05]
                opred: List[Optional[PinKey]] = [None, None]
                arc_list: List[Tuple[PinKey, int, int, float]] = []
                if is_seq and op.upper() in _LAUNCH and clk_pin:
                    s_in = float(clk_slew.get(inst, 0.05))
                    drM, dfM, sr, sf = delay_pair(cmax, clk_pin, op, s_in, load)
                    drN, dfN, srN, sfN = delay_pair(cmin, clk_pin, op, s_in, load)
                    if drM == 0.05 and dfM == 0.05:
                        drM = dfM = 0.15
                        sr = sf = s_in
                    lat = float(clk_lat.get(inst, 0.0))
                    omax = [lat * rc_max + drM, lat * rc_max + dfM]
                    omin = [lat * rc_min + drN, lat * rc_min + dfN]
                    osmax = [sr, sf]
                    osmin = [srN, sfN]
                    opred = [(inst, clk_pin), (inst, clk_pin)]
                else:
                    related = ci["related"][op] or in_pins or ["A"]
                    for rp in related:
                        k = (inst, rp)
                        imax = arr_max.get(k) or [0.0, 0.0]
                        imin = arr_min.get(k) or list(imax)
                        ismax = sl_max.get(k) or [0.05, 0.05]
                        ismin = sl_min.get(k) or [0.05, 0.05]
                        sense = ci["sense"].get((rp, op)) or _sta._timing_sense(cell, rp, op)
                        for r_in in (0, 1):
                            if sense == "negative_unate":
                                outs = (1 - r_in,)
                            elif sense == "non_unate":
                                outs = (0, 1)
                            else:
                                outs = (r_in,)
                            dM = delay_pair(cmax, rp, op, ismax[r_in], load)
                            dN = delay_pair(cmin, rp, op, ismin[r_in], load)
                            for r_out in outs:
                                dmax = dM[r_out]
                                arc_list.append((k, r_in, r_out, dmax))
                                c1 = imax[r_in] + dmax
                                c2 = imin[r_in] + dN[r_out]
                                if c1 > omax[r_out]:
                                    omax[r_out] = c1
                                    osmax[r_out] = dM[2 + r_out]
                                    opred[r_out] = k
                                if c2 < omin[r_out]:
                                    omin[r_out] = c2
                                    osmin[r_out] = dN[2 + r_out]
                    for r in (0, 1):
                        if omax[r] == -INF:
                            omax[r] = 0.0
                        if omin[r] == INF:
                            omin[r] = omax[r]
                arcs[key_o] = arc_list
                arr_max[key_o] = omax
                arr_min[key_o] = omin
                sl_max[key_o] = osmax
                sl_min[key_o] = osmin
                w = 0 if omax[0] >= omax[1] else 1
                if opred[w] is not None:
                    pred[key_o] = opred[w]
                if not net or net not in d.nets:
                    continue
                for si, sp in d.nets[net].get("pins", []):
                    k = (si, sp)
                    if k == key_o:
                        continue
                    wd = p.sd.get(k, 0.0) if p else 0.0
                    ws = p.ss.get(k, 0.0) if p else 0.0
                    merge(
                        k,
                        (omax[0] + wd * rc_max, omax[1] + wd * rc_max),
                        (omin[0] + wd * rc_min, omin[1] + wd * rc_min),
                        (math.hypot(osmax[0], ws), math.hypot(osmax[1], ws)),
                        (math.hypot(osmin[0], ws), math.hypot(osmin[1], ws)),
                        key_o,
                    )

        self.arr_max, self.arr_min, self.sl_max, self.sl_min = arr_max, arr_min, sl_max, sl_min
        self.pred, self.arcs, self.out_load = pred, arcs, out_load

        # ---- endpoints
        req: Dict[PinKey, List[float]] = {}
        setup: Dict[PinKey, float] = {}
        hold: Dict[PinKey, float] = {}
        hold_req: Dict[PinKey, float] = {}
        period = self.period
        lat_vals = list(clk_lat.values())
        lat_mean = sum(lat_vals) / len(lat_vals) if lat_vals else 0.0
        for inst, info in d.cells.items():
            cell = lib_cells.get(info["cell_type"], {})
            if not cell.get("is_sequential"):
                continue
            clk_pin = _sta._clock_pin(cell) or "CLK"
            checks: List[Tuple[str, str, str]] = []
            if "D" in cell.get("pins", {}):
                checks.append(("D", "setup", "hold"))
            for ap in async_constraint_pins(cell):
                if ap != "D":
                    checks.append((ap, "recovery", "removal"))
            cap_lat = float(clk_lat.get(inst, 0.0))
            c_slew = float(clk_slew.get(inst, 0.05))
            for dp, sk, hk in checks:
                k = (inst, dp)
                if k not in arr_max:
                    continue
                am = arr_max[k]
                w = 0 if am[0] >= am[1] else 1
                d_slew = sl_max[k][w]
                su = lookup_setup_hold(cell, dp, clk_pin, d_slew, c_slew, sk)
                ho = lookup_setup_hold(cell, dp, clk_pin, d_slew, c_slew, hk)
                su = self.setup_fb if su is None else su
                ho = self.hold_fb if ho is None else ho
                lfl = self.launch_flop(k) or inst
                if is_false_path(sdc, lfl, inst):
                    continue
                crpr = _sta._crpr_ns(lfl, inst, cts, rc_min, rc_max) if self.use_crpr else 0.0
                mcs = multicycle_offset(sdc, lfl, inst, "setup", period)
                mch = multicycle_offset(sdc, lfl, inst, "hold", period)
                rq = period + cap_lat * rc_min - su - self.uncertainty + crpr + mcs
                req[k] = [rq, rq]
                setup[k] = rq - max(am)
                hr = cap_lat * rc_max + ho - crpr - mch
                hold_req[k] = hr
                hold[k] = min(arr_min[k]) - hr
        for pname, pinfo in d.ports.items():
            if pinfo.get("direction") != "output":
                continue
            k = (f"PORT:{pname}", "PAD")
            if k not in arr_max:
                continue
            if is_false_path(sdc, "*", pname) or is_false_path(sdc, "*", f"PORT:{pname}"):
                continue
            od = port_output_delay_ns(sdc, pname, 0.0)
            lfl = self.launch_flop(k) or ""
            rq = period - od - self.setup_fb - self.uncertainty + multicycle_offset(sdc, lfl, pname, "setup", period)
            req[k] = [rq, rq]
            setup[k] = rq - max(arr_max[k])
            hr = self.hold_fb - od - multicycle_offset(sdc, lfl, pname, "hold", period)
            hold_req[k] = hr
            hold[k] = min(arr_min[k]) - hr
        self.setup_slack, self.hold_slack, self.hold_req = setup, hold, hold_req
        self.lat_mean = lat_mean

        # ---- required times (setup) backwards
        for inst in reversed(order):
            info = d.cells[inst]
            for op in _cell_info(lib_cells.get(info["cell_type"], {}))["outs"]:
                key_o = (inst, op)
                net = drv_net.get(key_o) or info.get("pins", {}).get(op)
                p = par.get(net) if net else None
                ro = [INF, INF]
                if net and net in d.nets:
                    for si, sp in d.nets[net].get("pins", []):
                        k = (si, sp)
                        if k == key_o:
                            continue
                        rs = req.get(k)
                        if rs is None:
                            continue
                        wd = (p.sd.get(k, 0.0) if p else 0.0) * rc_max
                        if rs[0] - wd < ro[0]:
                            ro[0] = rs[0] - wd
                        if rs[1] - wd < ro[1]:
                            ro[1] = rs[1] - wd
                if ro[0] == INF and ro[1] == INF:
                    continue
                prev = req.get(key_o)
                if prev is not None:
                    ro = [min(ro[0], prev[0]), min(ro[1], prev[1])]
                req[key_o] = ro
                for k, r_in, r_out, dmax in arcs.get(key_o, ()):
                    v = ro[r_out] - dmax
                    cur = req.get(k)
                    if cur is None:
                        cur = req[k] = [INF, INF]
                    if v < cur[r_in]:
                        cur[r_in] = v
        # primary-input driver pins
        for net, ninfo in d.nets.items():
            drv = ninfo.get("driver")
            if not drv or not str(drv[0]).startswith("PORT:"):
                continue
            p = par.get(net)
            ro = [INF, INF]
            for si, sp in ninfo.get("pins", []):
                rs = req.get((si, sp))
                if rs is None or (si, sp) == tuple(drv):
                    continue
                wd = (p.sd.get((si, sp), 0.0) if p else 0.0) * rc_max
                ro = [min(ro[0], rs[0] - wd), min(ro[1], rs[1] - wd)]
            req[(drv[0], drv[1])] = ro
        self.req = req
        vals = list(setup.values())
        self.wns = min(vals) if vals else 0.0
        self.tns = sum(v for v in vals if v < 0)
        hv = list(hold.values())
        self.hold_wns = min(hv) if hv else 0.0
        self.hold_tns = sum(v for v in hv if v < 0)
        self.result_valid = True
        return self

    # --------------------------------------------------------------- queries
    def slack(self, key: PinKey) -> float:
        a = self.arr_max.get(key)
        r = self.req.get(key)
        if a is None or r is None:
            return INF
        return min(r[0] - a[0], r[1] - a[1])

    def cell_slack(self, inst: str) -> float:
        info = self.d.cells.get(inst)
        if not info:
            return INF
        cell = self.d.library.get("cells", {}).get(info["cell_type"], {})
        return min((self.slack((inst, op)) for op in _sta._default_output_pins(cell)), default=INF)

    def net_slack(self, net: str) -> float:
        drv = (self.d.nets.get(net) or {}).get("driver")
        return self.slack((drv[0], drv[1])) if drv else INF

    def launch_flop(self, key: PinKey) -> Optional[str]:
        cur = self.pred.get(key)
        hops = 0
        launch = getattr(self, "launch", set())
        while cur is not None and hops < 100000:
            if cur[0] in launch and cur[1].upper() in _LAUNCH:
                return cur[0]
            nxt = self.pred.get(cur)
            if nxt == cur:
                break
            cur = nxt
            hops += 1
        return None

    def path(self, endpoint: PinKey) -> List[PinKey]:
        out: List[PinKey] = []
        cur: Optional[PinKey] = endpoint
        seen: Set[PinKey] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            out.append(cur)
            cur = self.pred.get(cur)
        out.reverse()
        return out

    def worst_slew(self, key: PinKey) -> float:
        s = self.sl_max.get(key)
        return max(s) if s else 0.0

    def summary(self) -> Dict[str, float]:
        nv = sum(1 for v in self.setup_slack.values() if v < 0)
        nh = sum(1 for v in self.hold_slack.values() if v < 0)
        return {
            "setup_wns_ns": round(self.wns, 4),
            "setup_tns_ns": round(self.tns, 3),
            "setup_violations": nv,
            "hold_wns_ns": round(self.hold_wns, 4),
            "hold_tns_ns": round(self.hold_tns, 3),
            "hold_violations": nh,
        }


def _mst_parent(pts: List[Tuple[float, float]]) -> List[int]:
    """Prim's rectilinear MST rooted at pts[0]; returns parent index per node."""
    n = len(pts)
    if n > 64:
        return _mst_parent_large(pts)
    parent = [0] * n
    best = [INF] * n
    used = [False] * n
    used[0] = True
    x0, y0 = pts[0]
    for v in range(1, n):
        best[v] = abs(pts[v][0] - x0) + abs(pts[v][1] - y0)
    for _ in range(n - 1):
        u = -1
        bu = INF
        for v in range(1, n):
            if not used[v] and best[v] < bu:
                bu = best[v]
                u = v
        if u < 0:
            break
        used[u] = True
        xu, yu = pts[u]
        for v in range(1, n):
            if not used[v]:
                dv = abs(pts[v][0] - xu) + abs(pts[v][1] - yu)
                if dv < best[v]:
                    best[v] = dv
                    parent[v] = u
    return parent


def _mst_parent_large(pts: List[Tuple[float, float]]) -> List[int]:
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
    from scipy.spatial import cKDTree

    arr = np.asarray(pts, dtype=float)
    n = len(arr)
    k = min(n - 1, 10)
    tree = cKDTree(arr)
    dist, idx = tree.query(arr, k=k + 1, p=1)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].ravel()
    w = dist[:, 1:].ravel() + 1e-9
    g = coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
    mst = minimum_spanning_tree(g)
    sym = mst + mst.T
    order, pred = breadth_first_order(sym, 0, directed=False, return_predecessors=True)
    parent = [0] * n
    reached = set(int(v) for v in order)
    for v in range(1, n):
        pv = int(pred[v])
        parent[v] = pv if pv >= 0 else 0
    if len(reached) < n:  # disconnected kNN graph: hang the rest on the root
        for v in range(1, n):
            if v not in reached:
                parent[v] = 0
    return parent


def _bfs_order(parent: List[int]) -> List[int]:
    n = len(parent)
    children: List[List[int]] = [[] for _ in range(n)]
    for v in range(1, n):
        children[parent[v]].append(v)
    order = [0]
    head = 0
    while head < len(order):
        u = order[head]
        head += 1
        order.extend(children[u])
    if len(order) < n:  # cycles cannot happen, but be safe
        seen = set(order)
        order.extend(v for v in range(n) if v not in seen)
    return order
