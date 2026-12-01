"""Design-rule repair (max slew / cap / fanout), setup repair and hold repair.

* ``repair_design``: drivers that break max_capacitance, max_transition or
  the fanout limit are upsized; nets that still break a limit get a buffer
  tree built by recursive geometric bisection of their sinks.
* ``repair_setup``: walks the worst violating paths, resizes each cell to the
  drive strength with the best local gain (own delay, fanin load, output
  slew), and isolates non-critical sinks of critical high-fanout nets behind
  a buffer. Every pass is re-timed; a pass that makes WNS/TNS worse is undone.
* ``repair_hold``: pads hold-violating endpoints with delay cells in front of
  the capture pin, sized from the ff (hold) corner delay, limited by the
  endpoint's setup slack on the ss corner so setup is never broken.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

from pnr_tool.checkers import sta as _sta
from pnr_tool.design.object import DesignObject
from pnr_tool.opt.cells import CellLib, drive_of, signal_inputs, signal_outputs
from pnr_tool.opt.netedit import Editor
from pnr_tool.opt.timer import INF, Timer
from pnr_tool.pdk.lib_parser import lookup_cell_delay
from pnr_tool.pdk.tech import layer_rc_per_um

PinKey = Tuple[str, str]


def _delay(cell: Dict[str, Any], ip: str, op: str, slew: float, load: float) -> Tuple[float, float]:
    """Worst (rise/fall) delay and output slew."""
    dr, sr = lookup_cell_delay(cell, ip, op, slew, load, "rise")
    df, sf = lookup_cell_delay(cell, ip, op, slew, load, "fall")
    return max(dr, df), max(sr, sf)


def _out_pin(lib: CellLib, ctype: str) -> Optional[str]:
    outs = signal_outputs(lib.cells.get(ctype, {}))
    return outs[0] if len(outs) == 1 else None


# --------------------------------------------------------------------------
# design-rule repair
# --------------------------------------------------------------------------


def repair_design(design: DesignObject, ed: Editor, timer: Timer, config: Dict[str, Any], skip: Set[str]) -> Dict[str, Any]:
    ocfg = config.get("opt", {}) or {}
    max_fanout = int(ocfg.get("max_fanout", 16))
    slew_margin = float(ocfg.get("slew_margin", 0.8))  # fix at 80 % of the liberty limit
    cap_margin = float(ocfg.get("cap_margin", 0.8))
    lib = ed.lib
    bufs = lib.buffers()
    stats = {"drv_upsized": 0, "drv_buffers": 0, "drv_nets": 0}
    if not bufs:
        return stats
    timer.update()
    nets = list(design.nets.keys())
    for net in nets:
        if net in skip or net not in design.nets:
            continue
        ninfo = design.nets[net]
        drv = ninfo.get("driver")
        if not drv or (not drv[0].startswith("PORT:") and drv[0] not in design.cells):
            continue
        dinst, dpin = drv
        is_port = dinst.startswith("PORT:")
        ctype = "" if is_port else design.cells[dinst]["cell_type"]
        lcell = lib.cells.get(ctype, {})
        if not is_port and not signal_inputs(lcell):  # tie cells: constant nets need no repair
            continue
        sinks = [tuple(p) for p in ninfo["pins"] if tuple(p) != tuple(drv)]
        if not sinks:
            continue
        viol = _drv_violation(design, timer, lib, net, drv, sinks, max_fanout, slew_margin, cap_margin)
        if not viol:
            continue
        stats["drv_nets"] += 1
        # 1) upsize the driver if that alone fixes cap / slew
        if len(sinks) <= max_fanout and not is_port and not lcell.get("is_sequential"):
            if _upsize_for_load(design, ed, timer, lib, dinst, dpin, net, slew_margin, cap_margin):
                stats["drv_upsized"] += 1
                timer.invalidate(ed.flush())
                continue
        # 2) buffer tree
        n = _buffer_tree(design, ed, timer, lib, net, drv, sinks, max_fanout, cap_margin, bufs)
        stats["drv_buffers"] += n
        timer.invalidate(ed.flush())
    timer.update()
    return stats


def _drv_violation(design, timer: Timer, lib: CellLib, net, drv, sinks, max_fanout, slew_margin, cap_margin) -> bool:
    if len(sinks) > max_fanout:
        return True
    if drv[0].startswith("PORT:"):
        return any(
            timer.worst_slew((si, sp)) > slew_margin * lib.max_transition(design.cells.get(si, {}).get("cell_type", ""), sp)
            for si, sp in sinks
            if not si.startswith("PORT:")
        )
    ctype = design.cells[drv[0]]["cell_type"]
    load = timer.out_load.get((drv[0], drv[1]))
    if load is None:
        p = timer.par.get(net)
        load = p.load if p else 0.0
    mc = lib.max_capacitance(ctype, drv[1])
    if mc is not None and load > cap_margin * mc:
        return True
    lim = slew_margin * lib.max_transition(ctype, drv[1])
    if timer.worst_slew((drv[0], drv[1])) > lim:
        return True
    for si, sp in sinks:
        if si.startswith("PORT:"):
            continue
        st = design.cells.get(si, {}).get("cell_type", "")
        if timer.worst_slew((si, sp)) > slew_margin * lib.max_transition(st, sp):
            return True
    return False


def _upsize_for_load(design, ed: Editor, timer: Timer, lib: CellLib, inst, op, net, slew_margin, cap_margin) -> bool:
    ctype = design.cells[inst]["cell_type"]
    p = timer.par.get(net)
    load = p.load if p else timer.out_load.get((inst, op), 0.0)
    ins = signal_inputs(lib.cells[ctype])
    slew_in = max((timer.worst_slew((inst, ip)) for ip in ins), default=0.05)
    worst_sink_wire = max((p.ss.values() if p else [0.0]), default=0.0)
    for cand in lib.variants(ctype):
        if drive_of(cand) <= drive_of(ctype):
            continue
        cell = lib.ss[cand]
        mc = lib.max_capacitance(cand, op)
        if mc is not None and load > cap_margin * mc:
            continue
        lim = slew_margin * lib.max_transition(cand, op)
        worst = max(_delay(cell, ip, op, slew_in, load)[1] for ip in ins)
        if math.hypot(worst, worst_sink_wire) <= lim:
            ed.resize(inst, cand)
            return True
    return False


def _pick_buffer(lib: CellLib, bufs: List[str], load: float, cap_margin: float, slew_limit: float = 0.75) -> str:
    for b in bufs:
        op = _out_pin(lib, b) or "X"
        mc = lib.max_capacitance(b, op)
        if mc is not None and load > cap_margin * mc:
            continue
        ip = signal_inputs(lib.cells[b])[0]
        if _delay(lib.ss[b], ip, op, 0.2, load)[1] <= slew_limit:
            return b
    return bufs[-1]


def _buffer_tree(design, ed: Editor, timer: Timer, lib: CellLib, net, drv, sinks, max_fanout, cap_margin, bufs) -> int:
    """Split ``sinks`` into geometric groups, each behind its own buffer; recurse upward."""
    r_per, c_per = layer_rc_per_um(design.tech, timer.est_layer)
    det = timer.detour
    pts: Dict[PinKey, Tuple[float, float]] = {}
    for s in sinks:
        xy = _sta._pin_xy(design, s[0], s[1])
        if xy is not None:
            pts[s] = xy
    movable = [s for s in sinks if s in pts and not s[0].startswith("PORT:")]
    fixed = [s for s in sinks if s not in movable]
    max_load = float((timer.config.get("opt", {}) or {}).get("buffer_group_max_load_pf", 0.12))

    def group_load(g: List[PinKey]) -> float:
        cap = sum(_sta._pin_cap(design, i, p) for i, p in g)
        xs = [pts[s][0] for s in g]
        ys = [pts[s][1] for s in g]
        hp = (max(xs) - min(xs)) + (max(ys) - min(ys))
        return cap + c_per * hp * det * 1.2 * 1e12

    def split(g: List[PinKey], depth: int) -> List[List[PinKey]]:
        if len(g) <= max_fanout and group_load(g) <= max_load or len(g) <= 1:
            return [g]
        xs = [pts[s][0] for s in g]
        ys = [pts[s][1] for s in g]
        axis = 0 if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else 1
        g = sorted(g, key=lambda s: pts[s][axis])
        mid = len(g) // 2
        return split(g[:mid], depth + 1) + split(g[mid:], depth + 1)

    groups = split(movable, 0)
    inserted = 0
    level_nodes: List[Tuple[str, Tuple[float, float]]] = []
    if len(groups) == 1 and not fixed and len(movable) <= max_fanout:
        # single group: one buffer between driver and all sinks
        g = groups[0]
        cx = sum(pts[s][0] for s in g) / len(g)
        cy = sum(pts[s][1] for s in g) / len(g)
        b = _pick_buffer(lib, bufs, group_load(g), cap_margin)
        ed.insert_buffer(net, g, b, (cx, cy))
        return 1
    for g in groups:
        cx = sum(pts[s][0] for s in g) / len(g)
        cy = sum(pts[s][1] for s in g) / len(g)
        b = _pick_buffer(lib, bufs, group_load(g), cap_margin)
        buf, _new = ed.insert_buffer(net, g, b, (cx, cy))
        inserted += 1
        level_nodes.append((buf, (cx, cy)))
    # the driver now sees buffer inputs (+ fixed sinks); recurse if still too many
    if len(level_nodes) + len(fixed) > max_fanout:
        ninfo = design.nets[net]
        new_sinks = [tuple(p) for p in ninfo["pins"] if tuple(p) != tuple(drv)]
        inserted += _buffer_tree(design, ed, timer, lib, net, drv, new_sinks, max_fanout, cap_margin, bufs)
    return inserted


# --------------------------------------------------------------------------
# setup repair
# --------------------------------------------------------------------------


class _Undo:
    def __init__(self) -> None:
        self.actions: List[Tuple] = []

    def resize(self, inst: str, old: str) -> None:
        self.actions.append(("resize", inst, old))

    def buffer(self, buf: str, net: str, new_net: str) -> None:
        self.actions.append(("buffer", buf, net, new_net))

    def revert(self, design: DesignObject, ed: Editor) -> None:
        for act in reversed(self.actions):
            if act[0] == "resize":
                _k, inst, old = act
                if inst in design.cells:
                    ed.resize(inst, old)
            elif act[0] == "buffer":
                _k, buf, net, new_net = act
                if new_net in design.nets:
                    for si, sp in list(design.nets[new_net]["pins"]):
                        if si == buf:
                            continue
                        ed.connect(si, sp, net)
                ed.remove_cell(buf)
                ed.delete_net_if_empty(new_net)
        self.actions.clear()


def repair_setup(
    design: DesignObject,
    ed: Editor,
    timer: Timer,
    config: Dict[str, Any],
    skip: Set[str],
    allow_buffering: bool = True,
    size_flops: bool = True,
) -> Dict[str, Any]:
    ocfg = config.get("opt", {}) or {}
    margin = float(ocfg.get("setup_margin_ns", 0.0))
    max_iter = int(ocfg.get("setup_iterations", 30))
    max_paths = int(ocfg.get("setup_paths_per_iteration", 200))
    lib = ed.lib
    bufs = lib.buffers()
    timer.update()
    start = timer.summary()
    stats = {"resized": 0, "buffers": 0, "iterations": 0, "reverted": 0}
    best = (timer.wns, timer.tns)
    stall = 0
    for it in range(max_iter):
        if timer.wns >= margin:
            break
        stats["iterations"] = it + 1
        undo = _Undo()
        eps = sorted((s, k) for k, s in timer.setup_slack.items() if s < margin)[:max_paths]
        seen: Set[str] = set()
        crit_cells: List[Tuple[float, str, Optional[str], str]] = []
        for s, ep in eps:
            path = timer.path(ep)
            # walk (input pin -> output pin) pairs of cells on the path
            for a, b in zip(path, path[1:]):
                if a[0] != b[0] or a[0] in seen or a[0].startswith("PORT:"):
                    continue
                inst = a[0]
                seen.add(inst)
                crit_cells.append((timer.cell_slack(inst), inst, a[1], b[1]))
        crit_cells.sort()
        changed = 0
        for slack, inst, ip, op in crit_cells:
            if inst not in design.cells:
                continue
            ctype = design.cells[inst]["cell_type"]
            lcell = lib.cells.get(ctype, {})
            if lcell.get("is_sequential") and not size_flops:
                continue
            out_net = design.cells[inst]["pins"].get(op)
            if out_net in skip:
                continue
            best_c = _best_size(design, timer, lib, inst, ip, op)
            if best_c is not None and best_c != ctype:
                undo.resize(inst, ctype)
                ed.resize(inst, best_c)
                stats["resized"] += 1
                changed += 1
                continue
            if allow_buffering and bufs and out_net and not lcell.get("is_sequential"):
                r = _isolate_noncritical(design, ed, timer, lib, inst, op, out_net, bufs)
                if r is not None:
                    undo.buffer(*r)
                    stats["buffers"] += 1
                    changed += 1
        if not changed:
            break
        timer.invalidate(ed.flush())
        timer.update()
        if timer.wns < best[0] - 1e-3 and timer.tns < best[1] - 1e-3:
            undo.revert(design, ed)
            timer.invalidate(ed.flush())
            timer.update()
            stats["reverted"] += 1
            break
        if timer.wns > best[0] + 1e-3 or timer.tns > best[1] + 1e-3:
            stall = 0
        else:
            stall += 1
            if stall >= 3:
                break
        best = (max(best[0], timer.wns), max(best[1], timer.tns))
    stats["before"] = start
    stats["after"] = timer.summary()
    return stats


def _best_size(design, timer: Timer, lib: CellLib, inst: str, ip: str, op: str) -> Optional[str]:
    ctype = design.cells[inst]["cell_type"]
    variants = lib.variants(ctype)
    if len(variants) < 2:
        return None
    key_o = (inst, op)
    load = timer.out_load.get(key_o)
    if load is None:
        return None
    is_seq = lib.cells.get(ctype, {}).get("is_sequential")
    if is_seq:
        clk = _sta._clock_pin(lib.cells[ctype]) or "CLK"
        ip = clk
        slew_in = float((timer.cts.get("slew") or {}).get(inst, 0.05))
    else:
        slew_in = timer.worst_slew((inst, ip))
    # upstream driver of the critical input
    in_net = design.cells[inst]["pins"].get(ip)
    up = None
    if in_net and not is_seq:
        drv = (design.nets.get(in_net) or {}).get("driver")
        if drv and not drv[0].startswith("PORT:") and drv[0] in design.cells:
            up_type = design.cells[drv[0]]["cell_type"]
            up_load = timer.out_load.get((drv[0], drv[1]))
            up_ins = signal_inputs(lib.cells.get(up_type, {}))
            if up_load is not None and up_ins:
                up_slew = max(timer.worst_slew((drv[0], p)) for p in up_ins)
                up_ip = max(up_ins, key=lambda p: max(timer.arr_max.get((drv[0], p), [0.0, 0.0])))
                up = (lib.ss[up_type], up_ip, drv[1], up_slew, up_load)
    cur_cap = lib.input_cap(ctype, ip) if not is_seq else 0.0
    base_d, base_s = _delay(lib.ss[ctype], ip, op, slew_in, load)
    up_base = _delay(up[0], up[1], up[2], up[3], up[4])[0] if up else 0.0
    best = (0.0, ctype)
    for cand in variants:
        if cand == ctype or cand not in lib.ss:
            continue
        d, s = _delay(lib.ss[cand], ip, op, slew_in, load)
        gain = base_d - d - 0.25 * (s - base_s)
        if up is not None:
            dc = lib.input_cap(cand, ip) - cur_cap
            gain -= _delay(up[0], up[1], up[2], up[3], up[4] + dc)[0] - up_base
        if gain > best[0] + 0.002:
            best = (gain, cand)
    return best[1] if best[1] != ctype else None


def _isolate_noncritical(design, ed: Editor, timer: Timer, lib: CellLib, inst, op, net, bufs):
    """Move sinks with plenty of slack behind a buffer so the critical sinks see less load."""
    ninfo = design.nets.get(net)
    if not ninfo:
        return None
    sinks = [tuple(p) for p in ninfo["pins"] if tuple(p) != (inst, op)]
    if len(sinks) < 4:
        return None
    sl = {s: timer.slack(s) for s in sinks}
    worst = min(sl.values())
    buf = bufs[min(1, len(bufs) - 1)]
    bd = _delay(lib.ss[buf], signal_inputs(lib.cells[buf])[0], _out_pin(lib, buf) or "X", 0.1, 0.02)[0]
    loose = [s for s in sinks if sl[s] > worst + bd + 0.15 and not s[0].startswith("PORT:")]
    if len(loose) < 2 or len(loose) == len(sinks):
        return None
    pts = [_sta._pin_xy(design, i, p) for i, p in loose]
    pts = [p for p in pts if p is not None]
    if not pts:
        return None
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    load = sum(_sta._pin_cap(design, i, p) for i, p in loose)
    b = _pick_buffer(lib, bufs, load + 0.01, 0.8)
    new_buf, new_net = ed.insert_buffer(net, loose, b, (cx, cy))
    return new_buf, net, new_net


# --------------------------------------------------------------------------
# hold repair
# --------------------------------------------------------------------------


def repair_hold(design: DesignObject, ed: Editor, timer: Timer, config: Dict[str, Any], skip: Set[str]) -> Dict[str, Any]:
    ocfg = config.get("opt", {}) or {}
    hold_margin = float(ocfg.get("hold_margin_ns", 0.02))
    setup_margin = float(ocfg.get("setup_margin_ns", 0.0))
    max_iter = int(ocfg.get("hold_iterations", 8))
    lib = ed.lib
    cands = [c for c in lib.delay_cells() if c in lib.ff and c in lib.ss]
    stats: Dict[str, Any] = {"delay_cells": 0, "iterations": 0, "skipped_no_setup_room": 0}
    timer.update()
    stats["before"] = timer.summary()
    if not cands:
        return stats
    for it in range(max_iter):
        viol = [(s, k) for k, s in timer.hold_slack.items() if s < hold_margin]
        if not viol:
            break
        stats["iterations"] = it + 1
        groups: Dict[str, List[Tuple[float, PinKey]]] = {}
        for s, k in viol:
            if k[0].startswith("PORT:"):
                continue
            net = design.cells.get(k[0], {}).get("pins", {}).get(k[1])
            if not net or net in skip:
                continue
            groups.setdefault(net, []).append((s, k))
        inserted = 0
        for net, members in groups.items():
            need = max(hold_margin - s for s, _k in members)
            room = min(timer.setup_slack.get(k, INF) for _s, k in members) - setup_margin
            sinks = [k for _s, k in members]
            load = sum(_sta._pin_cap(design, i, p) for i, p in sinks) + 0.004
            pick = _pick_delay_cell(lib, cands, need, room, load)
            if pick is None:
                stats["skipped_no_setup_room"] += 1
                continue
            cell, _dff, _dss = pick
            xy = [_sta._pin_xy(design, i, p) for i, p in sinks]
            xy = [p for p in xy if p is not None]
            at = (sum(p[0] for p in xy) / len(xy), sum(p[1] for p in xy) / len(xy)) if xy else (0.0, 0.0)
            ed.insert_buffer(net, sinks, cell, at, prefix="opt_hold")
            inserted += 1
        stats["delay_cells"] += inserted
        if not inserted:
            break
        timer.invalidate(ed.flush())
        timer.update()
    stats["after"] = timer.summary()
    return stats


def _pick_delay_cell(lib: CellLib, cands: List[str], need: float, room: float, load: float):
    """Smallest-ss-delay cell whose ff delay covers ``need``; else the largest that fits ``room``."""
    opts = []
    for c in cands:
        ip = signal_inputs(lib.cells[c])[0]
        op = _out_pin(lib, c) or "X"
        dff = min(
            lookup_cell_delay(lib.ff[c], ip, op, 0.05, load, "rise")[0],
            lookup_cell_delay(lib.ff[c], ip, op, 0.05, load, "fall")[0],
        )
        dss = _delay(lib.ss[c], ip, op, 0.15, load)[0]
        if dss > room:
            continue
        opts.append((dff, dss, c))
    if not opts:
        return None
    covering = [o for o in opts if o[0] >= need]
    if covering:
        dff, dss, c = min(covering, key=lambda o: (o[1], o[0]))
    else:
        dff, dss, c = max(opts, key=lambda o: o[0] / max(o[1], 1e-6))
    return c, dff, dss
