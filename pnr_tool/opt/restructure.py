"""Timing-driven restructuring of associative chains (AND / OR / XOR).

Synthesis often leaves linear chains such as ``g1 = a0|a1; g2 = g1|a2; ...``
(incrementers, comparators, reduction operators). Each link is one gate delay,
so a 64-bit chain is 63 gates deep. When the chain is timing critical it is
rebuilt as a Sklansky parallel-prefix network over the same leaf signals:
every intermediate output another gate still uses (a "tap") is kept, under its
original net name, and depth drops to ceil(log2 n).

The function of every kept net is unchanged because AND, OR and XOR are
associative and the leaf order is preserved (XOR needs that, AND/OR do not).
Chains are detected from the liberty ``function`` of each cell, so any cell
family that is a plain AND/OR/XOR of all its inputs qualifies.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

from pnr_tool.design.object import DesignObject
from pnr_tool.opt.cells import CellLib, signal_inputs, signal_outputs
from pnr_tool.opt.netedit import Editor
from pnr_tool.opt.timer import Timer


def _chains(design: DesignObject, lib: CellLib, timer: Timer, skip_nets: Set[str]) -> List[List[str]]:
    cells = design.cells
    op_of: Dict[str, str] = {}
    for inst, info in cells.items():
        if not info.get("pins"):
            continue
        op = lib.assoc(info["cell_type"])
        if op and not any(n in skip_nets for n in info["pins"].values()):
            op_of[inst] = op
    pred: Dict[str, Tuple[str, str]] = {}  # cell -> (pred cell, our pin it drives)
    for inst, op in op_of.items():
        info = cells[inst]
        lcell = lib.cells[info["cell_type"]]
        best = None
        for p in signal_inputs(lcell):
            net = info["pins"].get(p)
            drv = (design.nets.get(net) or {}).get("driver") if net else None
            if not drv or drv[0] not in op_of or op_of[drv[0]] != op or drv[0] == inst:
                continue
            a = timer.arr_max.get((drv[0], drv[1]))
            t = max(a) if a else 0.0
            if best is None or t > best[0]:
                best = (t, drv[0], p)
        if best is not None:
            pred[inst] = (best[1], best[2])
    # each cell may continue only one chain: keep the most critical successor
    succ: Dict[str, str] = {}
    for inst, (pc, _p) in pred.items():
        cur = succ.get(pc)
        if cur is None or timer.cell_slack(inst) < timer.cell_slack(cur):
            succ[pc] = inst
    pred = {i: v for i, v in pred.items() if succ.get(v[0]) == i}
    chains: List[List[str]] = []
    for inst in op_of:
        if inst in pred:
            continue
        if inst not in succ:
            continue
        chain = [inst]
        seen = {inst}
        while chain[-1] in succ:
            nxt = succ[chain[-1]]
            if nxt in seen:
                break
            seen.add(nxt)
            chain.append(nxt)
        chains.append(chain)
    return chains


def restructure_chains(
    design: DesignObject,
    editor: Editor,
    timer: Timer,
    config: Dict[str, Any],
    skip_nets: Set[str],
) -> Dict[str, Any]:
    ocfg = config.get("opt", {}) or {}
    min_len = int(ocfg.get("chain_min_length", 4))
    slack_margin = float(ocfg.get("setup_margin_ns", 0.0))
    lib = editor.lib
    done = 0
    removed = 0
    added = 0
    depth_before = 0
    depth_after = 0
    for chain in _chains(design, lib, timer, skip_nets):
        if len(chain) < min_len:
            continue
        if min(timer.cell_slack(c) for c in chain) >= slack_margin:
            continue
        res = _rebuild(design, editor, lib, chain)
        if res is None:
            continue
        done += 1
        removed += len(chain)
        added += res[0]
        depth_before = max(depth_before, len(chain))
        depth_after = max(depth_after, res[1])
    return {
        "chains": done,
        "cells_removed": removed,
        "cells_added": added,
        "max_depth_before": depth_before,
        "max_depth_after": depth_after,
    }


def _rebuild(design: DesignObject, ed: Editor, lib: CellLib, chain: List[str]) -> Optional[Tuple[int, int]]:
    cells = design.cells
    op = lib.assoc(cells[chain[0]]["cell_type"])
    op2 = lib.op_cell(op, 2, like=cells[chain[-1]]["cell_type"])
    if op2 is None:
        return None
    leaves: List[str] = []
    leaf_xy: List[Tuple[float, float]] = []
    taps: Dict[int, str] = {}
    chain_set = set(chain)
    out_nets: List[str] = []
    for i, inst in enumerate(chain):
        info = cells[inst]
        lcell = lib.cells[info["cell_type"]]
        outs = signal_outputs(lcell)
        if len(outs) != 1:
            return None
        out_net = info["pins"].get(outs[0])
        if not out_net:
            return None
        out_nets.append(out_net)
        xy = ed.center(inst) if inst in design.instances else (0.0, 0.0)
        prev_net = out_nets[i - 1] if i > 0 else None
        skipped = False
        for p in signal_inputs(lcell):
            n = info["pins"].get(p)
            if n is None:
                return None
            if prev_net is not None and n == prev_net and not skipped:
                skipped = True
                continue
            leaves.append(n)
            leaf_xy.append(xy)
        if i > 0 and not skipped:
            return None
    for i, inst in enumerate(chain):
        net = out_nets[i]
        nxt = chain[i + 1] if i + 1 < len(chain) else None
        others = [
            (si, sp)
            for si, sp in design.nets[net]["pins"]
            if si != inst and si != nxt
        ]
        if nxt is not None:
            # the next link may also use the net on a second pin
            n_next = sum(1 for si, _ in design.nets[net]["pins"] if si == nxt)
            if n_next > 1:
                others.append((nxt, "*"))
        if i == len(chain) - 1 or others or net in design.ports:
            taps[_end_index(i, chain, cells, lib)] = net
    if any(n in out_nets and n not in taps.values() for n in leaves):
        return None
    n = len(leaves)
    ends = sorted(taps)
    if not ends or ends[-1] != n:
        return None
    depth_new = math.ceil(math.log2(max(n, 2)))
    if depth_new >= len(chain):
        return None

    # 1) remove the chain
    for inst in chain:
        ed.remove_cell(inst)
    for net in out_nets:
        if net not in taps.values():
            ed.delete_net_if_empty(net)

    # 2) Sklansky prefix over the leaves, only the prefixes that are needed
    made: List[str] = []
    temp_of: Dict[str, str] = {}

    def at(lo: int, hi: int) -> Tuple[float, float]:
        pts = leaf_xy[lo:hi] or [(0.0, 0.0)]
        return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))

    a_pin, b_pin = signal_inputs(lib.cells[op2])[:2]
    y_pin = signal_outputs(lib.cells[op2])[0]

    def mk(a: str, b: str, lo: int, hi: int) -> str:
        net = ed.new_name("opt_rs_net")
        design.nets[net] = {"pins": [], "drivers": [], "driver": None}
        inst = ed.add_cell(op2, {a_pin: a, b_pin: b}, at(lo, hi), prefix="opt_rs")
        ed.connect(inst, y_pin, net)
        made.append(inst)
        temp_of[net] = inst
        return net

    def build(lo: int, hi: int, want: List[int]) -> Dict[int, str]:
        if hi - lo == 1:
            return {hi: leaves[lo]}
        mid = (lo + hi) // 2
        lw = [e for e in want if e <= mid]
        rw = [e for e in want if e > mid]
        need_l = sorted(set(lw) | ({mid} if rw else set()))
        left = build(lo, mid, need_l) if need_l else {}
        right = build(mid, hi, rw) if rw else {}
        out = {e: left[e] for e in lw}
        for e in rw:
            out[e] = mk(left[mid], right[e], lo, e)
        return out

    res = build(0, n, ends)

    # 3) drive the original tap nets from the new network
    for e, target in taps.items():
        src = res[e]
        drv_inst = temp_of.get(src)
        if drv_inst is None:
            # a tap equal to a single leaf (cannot happen for e >= 2); buffer it
            buf = lib.buffers()[0]
            ed.add_cell(buf, {signal_inputs(lib.cells[buf])[0]: src,
                              signal_outputs(lib.cells[buf])[0]: target}, at(0, e), prefix="opt_rs")
            continue
        for si, sp in list(design.nets[src]["pins"]):
            if si == drv_inst:
                continue
            ed.connect(si, sp, target)
        ed.connect(drv_inst, y_pin, target)
        ed.delete_net_if_empty(src)
    return len(made), depth_new


def _end_index(i: int, chain: List[str], cells: Dict[str, Any], lib: CellLib) -> int:
    """Number of leaves covered by the output of link ``i``."""
    total = 0
    for k in range(i + 1):
        nin = len(signal_inputs(lib.cells[cells[chain[k]]["cell_type"]]))
        total += nin if k == 0 else nin - 1
    return total
