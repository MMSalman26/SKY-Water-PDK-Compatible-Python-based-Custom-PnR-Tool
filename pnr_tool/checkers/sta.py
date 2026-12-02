"""OpenSTA-inspired STA: dual-corner NLDM, tree Elmore/D2M, CRPR, SDC subset."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from pnr_tool.checkers.sdc import (
    is_false_path,
    load_sdc,
    multicycle_offset,
    port_input_delay_ns,
    port_output_delay_ns,
    with_default_io_delays,
)
from pnr_tool.design.object import DesignObject
from pnr_tool.pdk.tech import layer_rc_per_um
from pnr_tool.pdk.lib_parser import (
    async_constraint_pins,
    lookup_cell_delay,
    lookup_setup_hold,
    related_pins_for_output,
)

PinKey = Tuple[str, str]
Point = Tuple[float, float]


def _pin_cap(design: DesignObject, inst: str, pin: str) -> float:
    if inst.startswith("PORT:"):
        return 0.005
    info = design.cells.get(inst)
    if info is None:
        return 0.002
    lib = design.library.get("cells", {}).get(info["cell_type"], {})
    return float(lib.get("pins", {}).get(pin, {}).get("capacitance", 0.002) or 0.002)


def _pin_xy(design: DesignObject, inst: str, pin: str) -> Optional[Point]:
    from pnr_tool.algorithms.pins import instance_pin_xy

    xy = instance_pin_xy(design, inst, pin)
    if xy is not None:
        return (float(xy[0]), float(xy[1]))
    if str(inst).startswith("PORT:"):
        pos = (design.meta.get("port_positions") or {}).get(str(inst).split(":", 1)[1])
        if pos is not None:
            return (float(pos[0]), float(pos[1]))
        return None
    inst_d = design.instances.get(inst)
    if inst_d is None:
        return None
    return (
        float(inst_d["x"]) + 0.5 * float(inst_d.get("width", 0.0)),
        float(inst_d["y"]) + 0.5 * float(inst_d.get("height", 0.0)),
    )


# (tech, {(layer, width): (r_per_um, c_per_um)}). Reset by run_sta and the
# electricals builders so a tech edited between runs is never served stale.
_RC_MEMO: List[Any] = [None, {}]


def _reset_rc_memo() -> None:
    _RC_MEMO[0] = None
    _RC_MEMO[1] = {}


def _rc_per_um(tech: dict, layer: str, width_um: Any) -> Tuple[float, float]:
    if _RC_MEMO[0] is not tech:
        _RC_MEMO[0] = tech
        _RC_MEMO[1] = {}
    key = (layer, width_um)
    try:
        got = _RC_MEMO[1].get(key)
    except TypeError:  # unhashable width
        return layer_rc_per_um(tech, layer, width_um)
    if got is None:
        got = _RC_MEMO[1][key] = layer_rc_per_um(tech, layer, width_um)
    return got


def _seg_rc(seg: dict, tech: dict, default_layer: str = "met2") -> Tuple[float, float, str]:
    """Width-aware R/C for a routed segment. Returns (R_ohm, C_F, layer)."""
    layers = tech.get("layers", {})
    length = abs(float(seg.get("x2", 0)) - float(seg.get("x1", 0))) + abs(
        float(seg.get("y2", 0)) - float(seg.get("y1", 0))
    )
    layer = str(seg.get("layer", default_layer))
    rc_layer = layer if layer in layers else default_layer
    r_per, c_per = _rc_per_um(tech, rc_layer, seg.get("width_um"))
    return r_per * length, c_per * length, layer


def _combine_slew(cell_slew: float, wire_slew: float) -> float:
    """Ramp slew in quadrature (Bakoglu), not a linear sum."""
    return math.hypot(float(cell_slew), float(wire_slew))


def _d2m_delay(elmore_ns: float) -> float:
    """D2M two-pole delay vs first-moment Elmore (Kahng/Pillage ~1.047×)."""
    return float(elmore_ns) * 1.047


def _ceff_pf(c_pin_pf: float, c_wire_pf: float, r_ohm: float, slew_ns: float) -> float:
    """Resistive-shielding Ceff for NLDM load (pin + shielded wire)."""
    c_wire_pf = max(0.0, float(c_wire_pf))
    c_pin_pf = max(0.0, float(c_pin_pf))
    if r_ohm <= 0.0 or c_wire_pf <= 0.0 or slew_ns <= 0.0:
        return c_pin_pf + c_wire_pf
    tau_ns = r_ohm * (c_wire_pf * 1e-12) * 1e9
    x = float(slew_ns) / max(tau_ns, 1e-9)
    x = min(x, 40.0)
    shield = 1.0 if x < 1e-6 else (1.0 - math.exp(-x)) / x
    shield = max(0.35, min(1.0, shield))
    return c_pin_pf + c_wire_pf * shield


def _rc_scales(config: Dict[str, Any]) -> Tuple[float, float]:
    sta = config.get("sta", {}) or {}
    return float(sta.get("rc_min_scale", 0.72)), float(sta.get("rc_max_scale", 1.08))


def _lib_cells(design: DesignObject, which: str) -> Dict[str, Any]:
    corners = design.library.get("corners") or {}
    if which in corners and corners[which]:
        return corners[which]
    return design.library.get("cells", {})


def _ss_delay_scale(design: DesignObject) -> float:
    if design.library.get("corners", {}).get("ss"):
        return 1.0
    return 1.35


def _topo_order(g: nx.DiGraph, cell_names: List[str]) -> Tuple[List[str], int]:
    """Topological order of the combinational graph.

    Sequential launch points are already cut out of ``g`` (see ``run_sta``), so
    any cycle left is a real combinational loop. Each one is broken by removing
    an edge inside the strongly connected component, repeatedly, until the graph
    is acyclic. Never falls back to netlist order.
    """
    try:
        return list(nx.topological_sort(g)), 0
    except nx.NetworkXUnfeasible:
        pass
    work = g.copy()
    broken = 0
    while True:
        sccs = [scc for scc in nx.strongly_connected_components(work) if len(scc) > 1]
        self_loops = list(nx.selfloop_edges(work))
        if not sccs and not self_loops:
            break
        for u, v in self_loops:
            work.remove_edge(u, v)
            broken += 1
        for scc in sccs:
            cycle = nx.find_cycle(work.subgraph(scc))
            u, v = cycle[-1][0], cycle[-1][1]
            if work.has_edge(u, v):
                work.remove_edge(u, v)
                broken += 1
    return list(nx.topological_sort(work)), broken


_LAUNCH_OUTPUTS = frozenset({"Q", "QN", "Q_N"})


def _is_launch_cell(cell: dict) -> bool:
    """Sequential cell whose outputs are all clock-launched (flop Q / Q_N)."""
    if not cell.get("is_sequential"):
        return False
    outs = [p.upper() for p in _default_output_pins(cell)]
    return bool(outs) and all(o in _LAUNCH_OUTPUTS for o in outs)


def _apply_wire_model(delay_ns: float, wire_model: str) -> float:
    if wire_model == "d2m":
        return _d2m_delay(delay_ns)
    return delay_ns


def _lumped_net_electricals(
    design: DesignObject,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Legacy whole-net π-Elmore (fallback / lumped_elmore mode)."""
    _reset_rc_memo()
    layers = design.tech.get("layers", {})
    default_layer = "met2"
    loads: Dict[str, float] = {}
    elmore: Dict[str, float] = {}
    wire_slew: Dict[str, float] = {}
    instances = design.instances

    for net, ninfo in design.nets.items():
        r_total = 0.0
        c_wire_f = 0.0
        length = 0.0
        prev_layer = None
        for seg in design.routing.get(net, ()):
            dx = abs(float(seg["x2"]) - float(seg["x1"]))
            dy = abs(float(seg["y2"]) - float(seg["y1"]))
            length += dx + dy
            r_seg, c_seg, layer = _seg_rc(seg, design.tech, default_layer)
            r_total += r_seg
            c_wire_f += c_seg
            if prev_layer is not None and layer != prev_layer:
                via = float(layers.get(layer, {}).get("via_r_ohm", 5.0))
                r_total += via
            prev_layer = layer

        driver = ninfo.get("driver")
        dkey = tuple(driver) if driver else None
        pins = ninfo.get("pins", [])
        pin_c_pf = 0.0
        for inst, pin in pins:
            if dkey is not None and (inst, pin) == dkey:
                continue
            pin_c_pf += _pin_cap(design, inst, pin)

        if length <= 0 and r_total <= 0:
            placed = [p for p in pins if p[0] in instances]
            if len(placed) >= 2:
                xs = [float(instances[p[0]]["x"]) for p in placed]
                ys = [float(instances[p[0]]["y"]) for p in placed]
                eff_len = (max(xs) - min(xs)) + (max(ys) - min(ys))
                r_per, c_per = layer_rc_per_um(design.tech, default_layer)
                r_total = r_per * eff_len
                c_wire_f = c_per * eff_len

        c_pin_f = pin_c_pf * 1e-12
        loads[net] = pin_c_pf + c_wire_f * 1e12
        elmore[net] = 0.69 * r_total * (c_wire_f * 0.5 + c_pin_f) * 1e9
        wire_slew[net] = 0.69 * r_total * (c_wire_f + c_pin_f) * 1e9 * 0.5
    return loads, elmore, wire_slew


def _tree_net_electricals(
    design: DesignObject,
) -> Tuple[
    Dict[str, float],
    Dict[str, float],
    Dict[str, float],
    Dict[str, Dict[PinKey, float]],
    Dict[str, Dict[PinKey, float]],
]:
    """Per-net load + per-sink tree Elmore / slew from routed segment graph."""
    _reset_rc_memo()
    layers = design.tech.get("layers", {})
    default_layer = "met2"
    loads: Dict[str, float] = {}
    elmore_net: Dict[str, float] = {}
    wire_slew_net: Dict[str, float] = {}
    sink_delay: Dict[str, Dict[PinKey, float]] = {}
    sink_slew: Dict[str, Dict[PinKey, float]] = {}

    lumped_l, lumped_e, lumped_s = _lumped_net_electricals(design)

    for net, ninfo in design.nets.items():
        loads[net] = lumped_l.get(net, 0.0)
        segs = list(design.routing.get(net, ()) or [])
        driver = ninfo.get("driver")
        pins = list(ninfo.get("pins", []) or [])
        if not segs or not driver:
            elmore_net[net] = lumped_e.get(net, 0.0)
            wire_slew_net[net] = lumped_s.get(net, 0.0)
            sink_delay[net] = {}
            sink_slew[net] = {}
            continue

        # Segment graph: nodes = snapped endpoints; edges with R, C
        snap = 0.5
        adj: Dict[Point, List[Tuple[Point, float, float]]] = defaultdict(list)

        def snap_pt(x: float, y: float) -> Point:
            return (round(x / snap) * snap, round(y / snap) * snap)

        for seg in segs:
            a = snap_pt(float(seg["x1"]), float(seg["y1"]))
            b = snap_pt(float(seg["x2"]), float(seg["y2"]))
            length = abs(a[0] - b[0]) + abs(a[1] - b[1])
            if length < 1e-12:
                continue
            r, c, _layer = _seg_rc(seg, design.tech, default_layer)
            adj[a].append((b, r, c))
            adj[b].append((a, r, c))

        d_xy = _pin_xy(design, driver[0], driver[1])
        if d_xy is None or not adj:
            elmore_net[net] = lumped_e.get(net, 0.0)
            wire_slew_net[net] = lumped_s.get(net, 0.0)
            sink_delay[net] = {}
            sink_slew[net] = {}
            continue

        root = snap_pt(d_xy[0], d_xy[1])
        # Attach root to nearest graph node
        if root not in adj:
            best = min(adj.keys(), key=lambda p: abs(p[0] - root[0]) + abs(p[1] - root[1]))
            dist = abs(best[0] - root[0]) + abs(best[1] - root[1])
            r_per_d, c_per_d = layer_rc_per_um(design.tech, default_layer)
            r = r_per_d * max(dist, snap)
            c = c_per_d * max(dist, snap)
            adj[root].append((best, r, c))
            adj[best].append((root, r, c))

        # BFS spanning tree from root; accumulate R_path and C_subtree later
        parent: Dict[Point, Optional[Point]] = {root: None}
        edge_rc: Dict[Tuple[Point, Point], Tuple[float, float]] = {}
        q: deque[Point] = deque([root])
        while q:
            u = q.popleft()
            for v, r, c in adj.get(u, []):
                if v in parent:
                    continue
                parent[v] = u
                edge_rc[(u, v)] = (r, c)
                q.append(v)

        # Subtree wire C at each node (bottom-up)
        children: Dict[Point, List[Point]] = defaultdict(list)
        for v, p in parent.items():
            if p is not None:
                children[p].append(v)

        # Pin capacitances attached to nearest tree nodes
        pin_c_at: Dict[Point, float] = defaultdict(float)
        pin_at_node: Dict[PinKey, Point] = {}
        node_list = list(parent.keys())
        node_xy = None
        if len(node_list) * len(pins) > 4096:
            # vectorised argmin: same distance expression, first minimum wins
            node_xy = np.array(node_list, dtype=float)
        for inst, pin in pins:
            if (inst, pin) == (driver[0], driver[1]):
                continue
            xy = _pin_xy(design, inst, pin)
            if xy is None or not parent:
                continue
            if node_xy is not None:
                dist = np.abs(node_xy[:, 0] - xy[0]) + np.abs(node_xy[:, 1] - xy[1])
                node = node_list[int(np.argmin(dist))]
            else:
                node = min(
                    parent.keys(),
                    key=lambda p: abs(p[0] - xy[0]) + abs(p[1] - xy[1]),
                )
            pin_at_node[(inst, pin)] = node
            pin_c_at[node] += _pin_cap(design, inst, pin) * 1e-12

        # Post-order for subtree C
        order: List[Point] = []
        stack = [root]
        seen = {root}
        while stack:
            u = stack.pop()
            order.append(u)
            for v in children.get(u, []):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        order.reverse()
        sub_c: Dict[Point, float] = {}
        for u in order:
            c_here = pin_c_at.get(u, 0.0)
            for v in children.get(u, []):
                r, c_edge = edge_rc.get((u, v), (0.0, 0.0))
                c_here += c_edge + sub_c.get(v, 0.0)
            sub_c[u] = c_here

        # Elmore to each node: sum R_edge * C_downstream along path
        delay_to: Dict[Point, float] = {root: 0.0}
        slew_to: Dict[Point, float] = {root: 0.0}
        pre: deque[Point] = deque([root])
        while pre:
            u = pre.popleft()
            for v in children.get(u, []):
                r, c_edge = edge_rc.get((u, v), (0.0, 0.0))
                c_down = c_edge * 0.5 + sub_c.get(v, 0.0)
                d = delay_to[u] + 0.69 * r * c_down * 1e9
                wire_s = 0.69 * r * (c_edge + sub_c.get(v, 0.0)) * 1e9 * 0.5
                s = _combine_slew(slew_to[u], wire_s)
                delay_to[v] = d
                slew_to[v] = s
                pre.append(v)

        sd: Dict[PinKey, float] = {}
        ss: Dict[PinKey, float] = {}
        for pk, node in pin_at_node.items():
            sd[pk] = float(delay_to.get(node, lumped_e.get(net, 0.0)))
            ss[pk] = float(slew_to.get(node, lumped_s.get(net, 0.0)))
        sink_delay[net] = sd
        sink_slew[net] = ss
        # Net-level summary = max sink delay (for port / legacy paths)
        if sd:
            elmore_net[net] = max(sd.values())
            wire_slew_net[net] = max(ss.values()) if ss else lumped_s.get(net, 0.0)
        else:
            elmore_net[net] = lumped_e.get(net, 0.0)
            wire_slew_net[net] = lumped_s.get(net, 0.0)

    return loads, elmore_net, wire_slew_net, sink_delay, sink_slew


def _driver_pin_nets(design: DesignObject) -> Dict[PinKey, str]:
    out: Dict[PinKey, str] = {}
    for net, ninfo in design.nets.items():
        driver = ninfo.get("driver")
        if driver:
            out.setdefault((driver[0], driver[1]), net)
    return out


def _default_input_pins(cell: dict) -> List[str]:
    return [
        p
        for p, info in cell.get("pins", {}).items()
        if info.get("direction") == "input" and not info.get("is_clock")
    ]


def _default_output_pins(cell: dict) -> List[str]:
    return [p for p, info in cell.get("pins", {}).items() if info.get("direction") == "output"]


def _clock_pin(cell: dict) -> Optional[str]:
    for p, info in cell.get("pins", {}).items():
        if info.get("is_clock"):
            return p
    if "CLK" in cell.get("pins", {}):
        return "CLK"
    return None


def _timing_sense(cell: dict, related: str, out_pin: str) -> str:
    """Return positive_unate / negative_unate / non_unate (default positive)."""
    pins = cell.get("pins", {})
    pinfo = pins.get(out_pin, {})
    for t in pinfo.get("timing_arcs", []) or []:
        if t.get("related_pin") == related:
            return str(t.get("timing_sense") or "positive_unate")
    for t in pinfo.get("timing", []) or []:
        if t.get("related_pin") == related:
            return str(t.get("timing_sense") or "positive_unate")
    for arc in cell.get("timing_arcs", []) or []:
        if arc.get("related_pin") == related and (
            arc.get("output_pin") == out_pin or arc.get("pin") == out_pin
        ):
            return str(arc.get("timing_sense") or "positive_unate")
    return "positive_unate"


_CLK_BUF_HINTS = ("clkbuf", "clkinv", "buf_", "inv_", "clkdlybuf", "clkdlyinv")


def _clock_buffer_pins(design: DesignObject, inst: str) -> Optional[Tuple[str, str]]:
    """(input pin, output pin) if ``inst`` is a single-input single-output buffer/inverter."""
    info = design.cells.get(inst)
    if info is None:
        return None
    ctype = str(info.get("cell_type", ""))
    if not any(h in ctype for h in _CLK_BUF_HINTS):
        return None
    pins = design.library.get("cells", {}).get(ctype, {}).get("pins", {})
    ins = [p for p, i in pins.items() if i.get("direction") == "input"]
    outs = [p for p, i in pins.items() if i.get("direction") == "output"]
    if len(ins) != 1 or len(outs) != 1:
        return None
    return ins[0], outs[0]


def _net_driver(design: DesignObject, net: str) -> Optional[Tuple[str, str]]:
    """The net's driver pin; falls back to the first output pin when drivers
    have not been inferred yet (e.g. right after CTS rewires a net)."""
    ninfo = design.nets.get(net, {})
    drv = ninfo.get("driver")
    if drv:
        return (drv[0], drv[1])
    lib = design.library.get("cells", {})
    for inst, pin in ninfo.get("pins", []) or []:
        if str(inst).startswith("PORT:"):
            if (design.ports.get(str(inst).split(":", 1)[1]) or {}).get("direction") == "input":
                return (inst, pin)
            continue
        ctype = design.cells.get(inst, {}).get("cell_type", "")
        if (lib.get(ctype, {}).get("pins", {}).get(pin, {}) or {}).get("direction") == "output":
            return (inst, pin)
    return None


def _propagated_clock(
    design: DesignObject,
    loads: Optional[Dict[str, float]] = None,
    sink_delay: Optional[Dict[str, Dict[PinKey, float]]] = None,
    sink_slew: Optional[Dict[str, Dict[PinKey, float]]] = None,
) -> Dict[str, Any]:
    """Per-sink clock arrival by walking the real clock network.

    Every sequential clock pin is traced up through buffers/inverters to its
    source. Arrivals then propagate down: each buffer's NLDM delay at its
    actual input slew and output load, plus the routed (tree Elmore) wire
    delay to each pin. Works for trees built by CTS and for buffers already
    in the netlist, and gives the buffer path of each sink for CRPR.
    """
    lib_cells = design.library.get("cells", {})
    loads = loads or {}
    sink_delay = sink_delay or {}
    sink_slew = sink_slew or {}
    r_per, c_per = layer_rc_per_um(design.tech, "met2")

    def wire(net: str, inst: str, pin: str, src: Optional[Point]) -> float:
        d = (sink_delay.get(net) or {}).get((inst, pin))
        if d is not None:
            return float(d)
        dst = _pin_xy(design, inst, pin)
        if src is None or dst is None:
            return 0.0
        dist = abs(src[0] - dst[0]) + abs(src[1] - dst[1])
        return 0.69 * (r_per * dist) * (c_per * dist * 0.5) * 1e9

    def net_load(net: str) -> float:
        if net in loads:
            return float(loads[net])
        return sum(_pin_cap(design, i, p) for i, p in design.nets.get(net, {}).get("pins", []))

    # clock sinks: clock pins of launch cells
    sinks: List[Tuple[str, str, str]] = []
    for inst, info in design.cells.items():
        cell = lib_cells.get(info.get("cell_type", ""), {})
        if not _is_launch_cell(cell):
            continue
        cp = _clock_pin(cell)
        net = (info.get("pins") or {}).get(cp) if cp else None
        if net:
            sinks.append((inst, cp, net))

    arr: Dict[str, Tuple[float, float, List[str]]] = {}  # net -> (arrival, slew, buffer path)
    node_arr: Dict[str, float] = {"__clkport__": 0.0}  # buffer -> arrival at its output

    def net_arrival(net: str, depth: int = 0) -> Tuple[float, float, List[str]]:
        if net in arr:
            return arr[net]
        arr[net] = (0.0, 0.05, [])  # cycle guard
        drv = _net_driver(design, net)
        res = (0.0, 0.05, [])
        if drv and depth < 64:
            inst, out_pin = drv
            bp = _clock_buffer_pins(design, inst)
            if bp is not None:
                in_pin = bp[0]
                in_net = (design.cells[inst].get("pins") or {}).get(in_pin)
                if in_net:
                    a_in, s_in, path = net_arrival(in_net, depth + 1)
                    src = None
                    d_in = _net_driver(design, in_net)
                    if d_in:
                        src = _pin_xy(design, d_in[0], d_in[1])
                    a_in += wire(in_net, inst, in_pin, src)
                    ws = (sink_slew.get(in_net) or {}).get((inst, in_pin))
                    if ws is not None:
                        s_in = _combine_slew(s_in, float(ws))
                    cell = lib_cells.get(design.cells[inst]["cell_type"], {})
                    d, so = lookup_cell_delay(cell, in_pin, out_pin, s_in, net_load(net), "rise")
                    res = (a_in + d, so, path + [inst])
        arr[net] = res
        if res[2]:
            node_arr[res[2][-1]] = res[0]
        return res

    lat: Dict[str, float] = {}
    slew_out: Dict[str, float] = {}
    paths: Dict[str, List[str]] = {}
    for inst, cp, net in sinks:
        a, s_net, path = net_arrival(net)
        src = None
        drv = _net_driver(design, net)
        if drv:
            src = _pin_xy(design, drv[0], drv[1])
        lat[inst] = a + wire(net, inst, cp, src)
        ws = (sink_slew.get(net) or {}).get((inst, cp))
        slew_out[inst] = _combine_slew(s_net, float(ws)) if ws is not None else s_net
        paths[inst] = ["__clkport__"] + path
    return {"lat": lat, "path": paths, "slew": slew_out, "node_arr": node_arr}


def _cts_timing(
    design: DesignObject,
    config: Dict[str, Any],
    loads: Optional[Dict[str, float]] = None,
    sink_delay: Optional[Dict[str, Dict[PinKey, float]]] = None,
    sink_slew: Optional[Dict[str, Dict[PinKey, float]]] = None,
) -> Dict[str, Any]:
    """CTS launch latency, slew, and root→sink buffer path (for CRPR)."""
    sta_cfg = config.get("sta", {}) or {}
    if not sta_cfg.get("use_cts_latency", True):
        return {"lat": {}, "path": {}, "slew": {}}
    if str(sta_cfg.get("clock_latency_model", "propagated")) == "propagated":
        return _propagated_clock(design, loads, sink_delay, sink_slew)
    lat = _cts_latency_map(design, config)
    paths: Dict[str, List[str]] = {}
    slew: Dict[str, float] = {}
    tree = design.clock_tree or {}
    for _clk, info in (tree.get("clock_nets") or {}).items():
        root = info.get("root") or "__clkport__"
        levels = info.get("levels") or []
        sinks = info.get("sinks") or {}
        level_by_net = {lvl.get("net"): lvl for lvl in levels if lvl.get("net")}
        for net_name, members in sinks.items():
            lvl = level_by_net.get(net_name) or {}
            buf = lvl.get("buffer") or root
            path = [str(root)]
            if buf and buf != root:
                path.append(str(buf))
            for inst in members:
                paths[inst] = path
                slew[inst] = 0.05 + 0.25 * abs(lat.get(inst, 0.0))
    for inst, delay in lat.items():
        paths.setdefault(inst, ["__clkport__"])
        slew.setdefault(inst, 0.05 + 0.25 * abs(delay))
    return {"lat": lat, "path": paths, "slew": slew}


def _crpr_ns(
    launch: Optional[str],
    capture: Optional[str],
    cts: Dict[str, Any],
    rc_min: float,
    rc_max: float,
) -> float:
    """Common-path pessimism removal: credit late−early on the shared clock prefix."""
    if not capture:
        return 0.0
    p_l = list((cts.get("path") or {}).get(launch or "", ["__clkport__"]))
    p_c = list((cts.get("path") or {}).get(capture, ["__clkport__"]))
    common = 0
    for a, b in zip(p_l, p_c):
        if a != b:
            break
        common += 1
    lat_map = cts.get("lat") or {}
    lat_l = float(lat_map.get(launch or "", 0.0))
    lat_c = float(lat_map.get(capture, 0.0))
    node_arr = cts.get("node_arr")
    if node_arr is not None:
        # exact: the clock arrival at the last buffer both paths share
        if launch == capture:
            shared = lat_c
        elif common and launch:
            shared = float(node_arr.get(p_c[common - 1], 0.0))
        else:
            shared = 0.0
        return max(0.0, shared * max(0.0, rc_max - rc_min))
    denom = max(max(len(p_l), len(p_c)), 1)
    frac = common / denom if common else (1.0 if launch == capture else 0.35)
    shared = min(lat_l, lat_c) if launch else lat_c
    shared = abs(shared) * frac
    return max(0.0, shared * max(0.0, rc_max - rc_min))


def _cts_latency_map(design: DesignObject, config: Dict[str, Any]) -> Dict[str, float]:
    """Map sequential instance -> clock arrival (ns) from CTS geometry."""
    sta_cfg = config.get("sta", {})
    if not sta_cfg.get("use_cts_latency", True):
        return {}
    tree = design.clock_tree or {}
    clock_nets = tree.get("clock_nets", {})
    layers = design.tech.get("layers", {})
    r_per, c_per = layer_rc_per_um(design.tech, "met2")
    lib_cells = design.library.get("cells", {})

    lat: Dict[str, float] = {}
    for _clk, info in clock_nets.items():
        root = info.get("root")
        levels = info.get("levels") or []
        sinks = info.get("sinks") or {}

        root_delay = 0.05
        if root and root in design.cells:
            ctype = design.cells[root]["cell_type"]
            cell = lib_cells.get(ctype, {})
            d, _ = lookup_cell_delay(cell, "A", "X", 0.05, 0.05, "rise")
            if d == 0.05:
                d, _ = lookup_cell_delay(cell, "A", "Y", 0.05, 0.05, "rise")
            root_delay = d if d != 0.05 else 0.08

        if info.get("pre_existing_buffers", 0) and not levels:
            minx, miny, maxx, maxy = design.die_area
            diag = (maxx - minx) + (maxy - miny)
            base = 0.69 * (r_per * diag * 0.25) * (c_per * diag * 0.25) * 1e9
            for _net, members in sinks.items():
                for inst in members:
                    lat[inst] = root_delay + base
            continue

        root_xy = None
        if root and root in design.instances:
            root_xy = (
                float(design.instances[root]["x"]),
                float(design.instances[root]["y"]),
            )

        level_by_net = {lvl.get("net"): lvl for lvl in levels if lvl.get("net")}
        for net_name, members in sinks.items():
            lvl = level_by_net.get(net_name)
            buf_delay = 0.08
            buf_xy = root_xy
            if lvl:
                bname = lvl.get("buffer")
                if bname and bname in design.cells:
                    ctype = design.cells[bname]["cell_type"]
                    cell = lib_cells.get(ctype, {})
                    d, _ = lookup_cell_delay(cell, "A", "X", 0.05, 0.05, "rise")
                    if d == 0.05:
                        d, _ = lookup_cell_delay(cell, "A", "Y", 0.05, 0.05, "rise")
                    buf_delay = d if d != 0.05 else 0.08
                if bname and bname in design.instances:
                    buf_xy = (
                        float(design.instances[bname]["x"]),
                        float(design.instances[bname]["y"]),
                    )
                elif lvl.get("xy"):
                    buf_xy = (float(lvl["xy"][0]), float(lvl["xy"][1]))

            wire_root = 0.0
            if root_xy and buf_xy:
                dist = abs(root_xy[0] - buf_xy[0]) + abs(root_xy[1] - buf_xy[1])
                wire_root = 0.69 * (r_per * dist) * (c_per * dist * 0.5) * 1e9

            for inst in members:
                if inst not in design.instances:
                    continue
                sx = float(design.instances[inst]["x"])
                sy = float(design.instances[inst]["y"])
                if buf_xy:
                    dist = abs(buf_xy[0] - sx) + abs(buf_xy[1] - sy)
                else:
                    dist = 0.0
                wire_sink = 0.69 * (r_per * dist) * (c_per * dist * 0.5) * 1e9
                lat[inst] = root_delay + wire_root + buf_delay + wire_sink
    return lat


def _lookup_delay_pair(
    cell: dict, related: str, out_pin: str, slew: float, load: float
) -> Tuple[float, float, float, float]:
    dr, sr = lookup_cell_delay(cell, related, out_pin, slew, load, "rise")
    df, sf = lookup_cell_delay(cell, related, out_pin, slew, load, "fall")
    return dr, df, sr, sf


def _unate_delays(
    cell_max: dict,
    cell_min: dict,
    related: str,
    out_pin: str,
    in_slew: float,
    load: float,
    in_sense: str,
    t_sense: str,
    ss_scale: float,
) -> Tuple[float, float, str, float]:
    """Return (d_max, d_min, out_sense, out_slew) using ss/max and ff/min NLDM."""
    drM, dfM, sr, sf = _lookup_delay_pair(cell_max, related, out_pin, in_slew, load)
    drN, dfN, _, _ = _lookup_delay_pair(cell_min, related, out_pin, in_slew, load)
    if ss_scale != 1.0 and cell_max is cell_min:
        drM *= ss_scale
        dfM *= ss_scale
    if t_sense == "negative_unate":
        if in_sense == "rise":
            d_max, s_out, out_s = dfM, "fall", sf
            d_min = drN
        else:
            d_max, s_out, out_s = drM, "rise", sr
            d_min = dfN
    else:
        if in_sense == "rise":
            d_max, s_out, out_s = drM, "rise", sr
            d_min = dfN
        else:
            d_max, s_out, out_s = dfM, "fall", sf
            d_min = drN
        if t_sense == "non_unate":
            if max(drM, dfM) > d_max:
                d_max = max(drM, dfM)
                s_out = "rise" if drM >= dfM else "fall"
                out_s = sr if s_out == "rise" else sf
            d_min = min(drN, dfN)
    return d_max, d_min, s_out, out_s


def _net_r_ohm(design: DesignObject, net: str) -> float:
    segs = design.routing.get(net, ()) or ()
    r_tot = 0.0
    prev = None
    layers = design.tech.get("layers", {})
    for seg in segs:
        r, _c, layer = _seg_rc(seg, design.tech)
        r_tot += r
        if prev is not None and layer != prev:
            r_tot += float(layers.get(layer, {}).get("via_r_ohm", 5.0))
        prev = layer
    return r_tot


def _find_launch_flop(
    pred: Dict[PinKey, PinKey],
    start: PinKey,
    lib_cells: Dict[str, Any],
    design: DesignObject,
) -> Optional[str]:
    cur: Optional[PinKey] = pred.get(start)
    hops = 0
    # Deep paths (a 64-bit ripple chain is >130 pins) must reach their real
    # launch flop; stopping early made CRPR credit the capture flop's own
    # latency. ``pred`` is acyclic, the bound only guards bad input.
    while cur is not None and hops < 1_000_000:
        ci, cp = cur
        if ci in design.cells:
            cinfo = lib_cells.get(design.cells[ci]["cell_type"], {})
            if cinfo.get("is_sequential") and str(cp).upper() in ("Q", "QN"):
                return ci
        cur = pred.get(cur)
        hops += 1
    return None


def run_sta(
    design: DesignObject,
    config: Dict[str, Any],
    clock_period_ns: float = 10.0,
    _exclude_launch: Optional[frozenset] = None,
    _depth: int = 0,
) -> Dict[str, Any]:
    """Run STA. ``_exclude_launch``/``_depth`` are internal (false-path re-timing)."""
    _reset_rc_memo()
    exclude_launch = _exclude_launch or frozenset()
    sta_cfg = config.get("sta", {})
    setup_fb = float(sta_cfg.get("setup_ns", 0.05))
    hold_fb = float(sta_cfg.get("hold_ns", 0.02))
    sdc = load_sdc(config)
    uncertainty = float(
        sdc.get("uncertainty_ns")
        if sdc.get("uncertainty_ns") is not None
        else sta_cfg.get("uncertainty_ns", 0.05)
    )
    for clk in sdc.get("clocks") or []:
        if clk.get("period_ns"):
            clock_period_ns = float(clk["period_ns"])
            break
    sdc = with_default_io_delays(sdc, config, clock_period_ns)
    corner = sta_cfg.get("corner", "ff")
    wire_model = str(sta_cfg.get("wire_model", "tree_elmore"))
    use_per_sink_cts = bool(sta_cfg.get("use_per_sink_cts", True))
    use_ceff = bool(sta_cfg.get("use_ceff", True))
    use_crpr = bool(sta_cfg.get("use_crpr", True))
    rc_min, rc_max = _rc_scales(config)
    ss_scale = _ss_delay_scale(design)
    lib_ff = _lib_cells(design, "ff")
    lib_ss = _lib_cells(design, "ss")
    lib_cells = design.library.get("cells", {}) or lib_ff

    at_max: Dict[PinKey, float] = {}
    at_min: Dict[PinKey, float] = {}
    slew: Dict[PinKey, float] = {}
    sense_at: Dict[PinKey, str] = {}  # rise/fall of signal at pin for max path
    pred: Dict[PinKey, PinKey] = {}  # predecessor for critical path

    sink_delay: Dict[str, Dict[PinKey, float]] = {}
    sink_slew_map: Dict[str, Dict[PinKey, float]] = {}
    use_tree = wire_model in ("tree_elmore", "d2m")
    if use_tree:
        loads, elmore, wire_slew, sink_delay, sink_slew_map = _tree_net_electricals(design)
    else:
        loads, elmore, wire_slew = _lumped_net_electricals(design)
    if wire_model == "d2m":
        elmore = {k: _d2m_delay(v) for k, v in elmore.items()}
        sink_delay = {
            n: {pk: _d2m_delay(d) for pk, d in sd.items()} for n, sd in sink_delay.items()
        }

    driver_nets = _driver_pin_nets(design)
    cts = _cts_timing(design, config, loads, sink_delay, sink_slew_map)
    clk_lat = cts.get("lat") or {}
    clk_slew = cts.get("slew") or {}

    for pname, pinfo in design.ports.items():
        if pinfo.get("direction") == "input":
            key = (f"PORT:{pname}", "PAD")
            din = port_input_delay_ns(sdc, pname, 0.0)
            at_max[key] = din
            at_min[key] = din
            slew[key] = 0.05
            sense_at[key] = "rise"

    launch_cells = {
        inst
        for inst, info in design.cells.items()
        if _is_launch_cell(lib_cells.get(info["cell_type"], {}))
    }
    g = nx.DiGraph()
    for inst in design.cells:
        g.add_node(inst)
    for net, ninfo in design.nets.items():
        driver = ninfo.get("driver")
        if not driver:
            continue
        d_inst, d_pin = driver
        if str(d_inst).startswith("PORT:"):
            continue
        for s_inst, s_pin in ninfo.get("pins", []):
            if (s_inst, s_pin) == (d_inst, d_pin):
                continue
            if str(s_inst).startswith("PORT:"):
                continue
            if d_inst in design.cells and s_inst in design.cells:
                # Flop inputs are timing endpoints: their arrival is written when
                # the driver is processed, and Q depends only on the clock. An
                # edge here would turn every register feedback loop into a cycle.
                if s_inst in launch_cells:
                    continue
                g.add_edge(d_inst, s_inst, net=net, d_pin=d_pin, s_pin=s_pin)

    # Rise and fall are propagated separately (OpenSTA style). Per pin:
    #   rf_max[k] = {"rise": t, "fall": t}   latest arrival per transition
    #   rf_min[k]                            earliest arrival per transition
    #   rf_smax / rf_smin                    slew that goes with each
    # ``at_max``/``at_min``/``slew``/``sense_at`` keep the worst-of-both view
    # that the checks and reports below read.
    RF = ("rise", "fall")
    rf_max: Dict[PinKey, Dict[str, float]] = {}
    rf_min: Dict[PinKey, Dict[str, float]] = {}
    rf_smax: Dict[PinKey, Dict[str, float]] = {}
    rf_smin: Dict[PinKey, Dict[str, float]] = {}
    rf_pred: Dict[PinKey, Dict[str, Tuple[PinKey, str]]] = {}

    def _set_rf(key: PinKey, tmax: Dict[str, float], tmin: Dict[str, float],
                smax: Dict[str, float], smin: Dict[str, float]) -> None:
        rf_max[key], rf_min[key], rf_smax[key], rf_smin[key] = tmax, tmin, smax, smin

    def _merge_sink(key: PinKey, tmax: Dict[str, float], tmin: Dict[str, float],
                    smax: Dict[str, float], smin: Dict[str, float], src: PinKey) -> bool:
        """Fold one driver's arrivals into a sink pin; True if its max view changed."""
        cur_max = rf_max.setdefault(key, {r: -math.inf for r in RF})
        cur_min = rf_min.setdefault(key, {r: math.inf for r in RF})
        cur_smax = rf_smax.setdefault(key, {r: 0.05 for r in RF})
        cur_smin = rf_smin.setdefault(key, {r: 0.05 for r in RF})
        preds = rf_pred.setdefault(key, {})
        changed = False
        for r in RF:
            if tmax[r] > cur_max[r]:
                cur_max[r] = tmax[r]
                cur_smax[r] = smax[r]
                preds[r] = (src, r)
                changed = True
            if tmin[r] < cur_min[r]:
                cur_min[r] = tmin[r]
                cur_smin[r] = smin[r]
        return changed

    def _summarize(key: PinKey) -> None:
        tmax, tmin = rf_max[key], rf_min[key]
        worst = "rise" if tmax["rise"] >= tmax["fall"] else "fall"
        at_max[key] = tmax[worst]
        at_min[key] = min(tmin["rise"], tmin["fall"])
        slew[key] = rf_smax[key][worst]
        sense_at[key] = worst

    for net, ninfo in design.nets.items():
        driver = ninfo.get("driver")
        if driver and str(driver[0]).startswith("PORT:"):
            port_name = str(driver[0]).split(":", 1)[1]
            din = port_input_delay_ns(sdc, port_name, 0.0)
            for s_inst, s_pin in ninfo.get("pins", []):
                if str(s_inst).startswith("PORT:"):
                    continue
                key = (s_inst, s_pin)
                wd = sink_delay.get(net, {}).get(key, elmore.get(net, 0.0))
                ws = sink_slew_map.get(net, {}).get(key, wire_slew.get(net, 0.0))
                tmax = {r: din + wd * rc_max for r in RF}
                tmin = {r: din + wd * rc_min for r in RF}
                sl = {r: 0.05 + ws for r in RF}
                _set_rf(key, tmax, tmin, sl, dict(sl))
                _summarize(key)
                pred[key] = (driver[0], driver[1])

    order, loops_broken = _topo_order(g, list(design.cells.keys()))

    lib_cells = design.library.get("cells", {}) or lib_ff
    cell_delay_at: Dict[PinKey, float] = {}
    net_delay_at: Dict[PinKey, float] = {}
    for inst in order:
        ctype = design.cells[inst]["cell_type"]
        cell = lib_cells.get(ctype, {})
        cell_max = lib_ss.get(ctype, cell)
        cell_min = lib_ff.get(ctype, cell)
        in_pins = _default_input_pins(cell)
        out_pins = _default_output_pins(cell) or ["Y", "X", "Q"]
        is_seq = cell.get("is_sequential", False)
        clk_pin = _clock_pin(cell)
        scale_max = ss_scale if (ss_scale != 1.0 and cell_max is cell_min) else 1.0

        for op in out_pins:
            driven_net = driver_nets.get((inst, op))
            if driven_net is None:
                driven_net = design.cells[inst].get("pins", {}).get(op)
            load_raw = loads.get(driven_net, 0.0) if driven_net else 0.01
            r_net = _net_r_ohm(design, driven_net) if driven_net else 0.0
            in_slew_est = 0.05
            if is_seq and clk_pin:
                in_slew_est = float(clk_slew.get(inst, slew.get((inst, clk_pin), 0.05)))
            else:
                ins = _default_input_pins(cell)
                if ins:
                    in_slew_est = float(slew.get((inst, ins[0]), 0.05))
            if use_ceff and driven_net:
                c_pin = 0.0
                ninfo = design.nets.get(driven_net, {})
                dkey = tuple(ninfo.get("driver") or ())
                for s_inst, s_pin in ninfo.get("pins", []) or []:
                    if dkey and (s_inst, s_pin) == dkey:
                        continue
                    c_pin += _pin_cap(design, s_inst, s_pin)
                c_wire = max(0.0, load_raw - c_pin)
                load = _ceff_pf(c_pin, c_wire, r_net, in_slew_est)
            else:
                load = load_raw

            out_max = {r: -math.inf for r in RF}
            out_min = {r: math.inf for r in RF}
            out_smax = {r: 0.05 for r in RF}
            out_smin = {r: 0.05 for r in RF}
            out_cell_d = {r: 0.0 for r in RF}
            out_pred: Dict[str, PinKey] = {}

            if is_seq and op.upper() in _LAUNCH_OUTPUTS and clk_pin:
                in_slew = float(clk_slew.get(inst, 0.05))
                drM, dfM, sr, sf = _lookup_delay_pair(cell_max, clk_pin, op, in_slew, load)
                drN, dfN, srN, sfN = _lookup_delay_pair(cell_min, clk_pin, op, in_slew, load)
                if drM == 0.05 and dfM == 0.05:
                    drM = dfM = 0.15 * ss_scale
                    sr = sf = in_slew
                else:
                    drM *= scale_max
                    dfM *= scale_max
                launch_late = float(clk_lat.get(inst, 0.0)) * rc_max
                launch_early = float(clk_lat.get(inst, 0.0)) * rc_min
                if inst in exclude_launch:
                    # False-path re-timing: this flop launches nothing.
                    launch_late, launch_early = -1e9, 1e9
                out_max = {"rise": launch_late + drM, "fall": launch_late + dfM}
                out_min = {"rise": launch_early + drN, "fall": launch_early + dfN}
                out_smax = {"rise": sr, "fall": sf}
                out_smin = {"rise": srN, "fall": sfN}
                out_cell_d = {"rise": drM, "fall": dfM}
                out_pred = {r: (inst, clk_pin) for r in RF}
            else:
                related_list = related_pins_for_output(cell, op)
                candidates = related_list or in_pins or ["A"]
                for rp in candidates:
                    key = (inst, rp)
                    in_max = rf_max.get(key) or {r: 0.0 for r in RF}
                    in_min = rf_min.get(key) or {r: in_max[r] for r in RF}
                    in_smax = rf_smax.get(key) or {r: 0.05 for r in RF}
                    in_smin = rf_smin.get(key) or {r: 0.05 for r in RF}
                    t_sense = _timing_sense(cell, rp, op)
                    for r_in in RF:
                        if t_sense == "negative_unate":
                            outs = ("fall",) if r_in == "rise" else ("rise",)
                        elif t_sense == "non_unate":
                            outs = RF
                        else:
                            outs = (r_in,)
                        dM = _lookup_delay_pair(cell_max, rp, op, in_smax[r_in], load)
                        dN = _lookup_delay_pair(cell_min, rp, op, in_smin[r_in], load)
                        for r_out in outs:
                            k = 0 if r_out == "rise" else 1
                            d_max = dM[k] * scale_max
                            d_min = dN[k]
                            cand_max = in_max[r_in] + d_max
                            cand_min = in_min[r_in] + d_min
                            if cand_max > out_max[r_out]:
                                out_max[r_out] = cand_max
                                out_smax[r_out] = dM[2 + k]
                                out_cell_d[r_out] = d_max
                                out_pred[r_out] = key
                            if cand_min < out_min[r_out]:
                                out_min[r_out] = cand_min
                                out_smin[r_out] = dN[2 + k]
                for r in RF:
                    # No timed input at all -> 0; excluded (false-path) inputs stay ~-1e9.
                    if out_max[r] == -math.inf:
                        out_max[r] = 0.0
                    if out_min[r] == math.inf:
                        out_min[r] = out_max[r]

            key_o = (inst, op)
            _set_rf(key_o, out_max, out_min, out_smax, out_smin)
            _summarize(key_o)
            worst = sense_at[key_o]
            cell_delay_at[key_o] = out_cell_d[worst]
            if worst in out_pred:
                pred[key_o] = out_pred[worst]
            arr_max, arr_min = at_max[key_o], at_min[key_o]
            path_sense_max = worst

            if driven_net and driven_net in design.nets:
                for s_inst, s_pin in design.nets[driven_net].get("pins", []):
                    if (s_inst, s_pin) == (inst, op):
                        continue
                    key = (s_inst, s_pin)
                    wd = sink_delay.get(driven_net, {}).get(key, elmore.get(driven_net, 0.0))
                    ws = sink_slew_map.get(driven_net, {}).get(
                        key, wire_slew.get(driven_net, 0.0)
                    )
                    wd_max = wd * rc_max
                    wd_min = wd * rc_min
                    tmax = {r: out_max[r] + wd_max for r in RF}
                    tmin = {r: out_min[r] + wd_min for r in RF}
                    smax = {r: _combine_slew(out_smax[r], ws) for r in RF}
                    smin = {r: _combine_slew(out_smin[r], ws) for r in RF}
                    prev_worst = at_max.get(key, -math.inf)
                    _merge_sink(key, tmax, tmin, smax, smin, key_o)
                    _summarize(key)
                    if at_max[key] > prev_worst:
                        pred[key] = key_o
                        net_delay_at[key] = wd_max

    for pname, pinfo in design.ports.items():
        if pinfo.get("direction") != "output":
            continue
        net = pinfo.get("net") or pname
        ninfo = design.nets.get(net, {})
        driver = ninfo.get("driver")
        if driver:
            dkey = (driver[0], driver[1])
            pkey = (f"PORT:{pname}", "PAD")
            wd = sink_delay.get(net, {}).get(pkey, elmore.get(net, 0.0))
            at_max[pkey] = at_max.get(dkey, 0.0) + wd * rc_max
            at_min[pkey] = at_min.get(dkey, 0.0) + wd * rc_min
            sense_at[pkey] = sense_at.get(dkey, "rise")
            pred[pkey] = dkey
            net_delay_at[pkey] = wd * rc_max

    setup_eps: List[dict] = []
    hold_eps: List[dict] = []
    false_masked: Dict[str, str] = {}  # endpoint -> excluded false-path launch
    masked_rows: Dict[str, List[dict]] = {}

    lat_vals = list(clk_lat.values())
    if lat_vals:
        cts_summary = {
            "min_ns": float(min(lat_vals)),
            "max_ns": float(max(lat_vals)),
            "mean_ns": float(sum(lat_vals) / len(lat_vals)),
            "skew_ns": float(max(lat_vals) - min(lat_vals)),
        }
    else:
        cts_summary = {"min_ns": 0.0, "max_ns": 0.0, "mean_ns": 0.0, "skew_ns": 0.0}

    def _trace_path_detail(endpoint: PinKey) -> List[Dict[str, Any]]:
        pins: List[PinKey] = []
        cur: Optional[PinKey] = endpoint
        seen: set = set()
        while cur is not None and cur not in seen and len(pins) < 64:
            seen.add(cur)
            pins.append(cur)
            cur = pred.get(cur)
        pins.reverse()
        rows: List[Dict[str, Any]] = []
        for pk in pins:
            rows.append(
                {
                    "pin": f"{pk[0]}/{pk[1]}",
                    "arrival_ns": float(at_max.get(pk, 0.0)),
                    "slew_ns": float(slew.get(pk, 0.0)),
                    "cell_delay_ns": float(cell_delay_at.get(pk, 0.0)),
                    "net_delay_ns": float(net_delay_at.get(pk, 0.0)),
                    "sense": sense_at.get(pk, "rise"),
                }
            )
        return rows

    def _record_check(
        check: str,
        endpoint: str,
        pkey: PinKey,
        launch: Optional[str],
        capture: Optional[str],
        arrival: float,
        required: float,
        slack: float,
        launch_lat: float,
        capture_lat: float,
        path_sense: str,
        crpr: float,
        constraint_ns: float,
    ) -> None:
        row = {
            "check": check,
            "endpoint": endpoint,
            "arrival_ns": arrival,
            "required_ns": required,
            "slack_ns": slack,
            "launch_latency_ns": launch_lat,
            "capture_latency_ns": capture_lat,
            "path_sense": path_sense,
            "crpr_ns": crpr,
            "constraint_ns": constraint_ns,
            "slew_ns": float(slew.get(pkey, 0.05)),
            "launch": launch,
            "capture": capture,
        }
        if pkey in rf_max:
            row["arrival_rise_ns"] = rf_max[pkey]["rise"] if check in ("setup", "recovery") else rf_min[pkey]["rise"]
            row["arrival_fall_ns"] = rf_max[pkey]["fall"] if check in ("setup", "recovery") else rf_min[pkey]["fall"]
        if check in ("setup", "recovery"):
            setup_eps.append(row)
        else:
            hold_eps.append(row)

    def _seq_checks(
        inst: str,
        data_pin: str,
        clk_pin: str,
        cell: dict,
        setup_kind: str,
        hold_kind: str,
        setup_default: float,
        hold_default: float,
    ) -> None:
        pkey = (inst, data_pin)
        capture_lat = float(clk_lat.get(inst, 0.0))
        d_slew = slew.get(pkey, 0.05)
        c_slew = float(clk_slew.get(inst, 0.05))
        path_sense = sense_at.get(pkey, "rise")
        setup_ns = lookup_setup_hold(cell, data_pin, clk_pin, d_slew, c_slew, setup_kind)
        hold_ns = lookup_setup_hold(cell, data_pin, clk_pin, d_slew, c_slew, hold_kind)
        if setup_ns is None:
            setup_ns = setup_default
        if hold_ns is None:
            hold_ns = hold_default

        launch = _find_launch_flop(pred, pkey, lib_cells, design) if use_per_sink_cts else inst
        if launch is None:
            launch = inst
        launch_lat = float(clk_lat.get(launch, cts_summary["mean_ns"]))
        masked = is_false_path(sdc, launch, inst)
        n_setup, n_hold = len(setup_eps), len(hold_eps)
        crpr = _crpr_ns(launch, inst, cts, rc_min, rc_max) if use_crpr else 0.0
        mc_setup = multicycle_offset(sdc, launch, inst, "setup", clock_period_ns)
        mc_hold = multicycle_offset(sdc, launch, inst, "hold", clock_period_ns)
        capture_early = capture_lat * rc_min
        capture_late = capture_lat * rc_max
        arrival_max = at_max.get(pkey, 0.0)
        arrival_min = at_min.get(pkey, arrival_max)
        req_setup = clock_period_ns + capture_early - setup_ns - uncertainty + crpr + mc_setup
        req_hold = capture_late + hold_ns - crpr - mc_hold
        _record_check(
            setup_kind,
            f"{inst}/{data_pin}",
            pkey,
            launch,
            inst,
            arrival_max,
            req_setup,
            req_setup - arrival_max,
            launch_lat,
            capture_lat,
            path_sense,
            crpr,
            setup_ns,
        )
        _record_check(
            hold_kind,
            f"{inst}/{data_pin}",
            pkey,
            launch,
            inst,
            arrival_min,
            req_hold,
            arrival_min - req_hold,
            launch_lat,
            capture_lat,
            path_sense,
            crpr,
            hold_ns,
        )
        if masked:
            # The worst path into this endpoint is a false path, but other
            # launch points may still reach it. Hold the rows back and re-time
            # the endpoint with this launch excluded instead of dropping it.
            key_ep = f"{inst}/{data_pin}"
            false_masked[key_ep] = launch
            masked_rows[key_ep] = setup_eps[n_setup:] + hold_eps[n_hold:]
            del setup_eps[n_setup:]
            del hold_eps[n_hold:]

    for inst, info in design.cells.items():
        cell = lib_cells.get(info["cell_type"], {})
        if not cell.get("is_sequential"):
            continue
        clk_pin = _clock_pin(cell) or "CLK"
        data_pin = "D" if "D" in cell.get("pins", {}) else None
        if data_pin is not None:
            _seq_checks(inst, data_pin, clk_pin, cell, "setup", "hold", setup_fb, hold_fb)
        for apin in async_constraint_pins(cell):
            if apin == data_pin:
                continue
            _seq_checks(inst, apin, clk_pin, cell, "recovery", "removal", setup_fb, hold_fb)

    for pname, pinfo in design.ports.items():
        if pinfo.get("direction") != "output":
            continue
        key = (f"PORT:{pname}", "PAD")
        if is_false_path(sdc, "*", pname) or is_false_path(sdc, "*", f"PORT:{pname}"):
            continue
        arrival_max = at_max.get(key, 0.0)
        arrival_min = at_min.get(key, arrival_max)
        od = port_output_delay_ns(sdc, pname, 0.0)
        launch = _find_launch_flop(pred, key, lib_cells, design)
        launch_lat = float(clk_lat.get(launch or "", 0.0))
        crpr = 0.0
        mc_setup = multicycle_offset(sdc, launch or "", pname, "setup", clock_period_ns)
        mc_hold = multicycle_offset(sdc, launch or "", pname, "hold", clock_period_ns)
        req_setup = clock_period_ns - od - setup_fb - uncertainty + mc_setup
        req_hold = hold_fb - od - mc_hold
        _record_check(
            "setup",
            f"PORT:{pname}/PAD",
            key,
            launch,
            None,
            arrival_max,
            req_setup,
            req_setup - arrival_max,
            launch_lat,
            0.0,
            sense_at.get(key, "max"),
            crpr,
            setup_fb,
        )
        _record_check(
            "hold",
            f"PORT:{pname}/PAD",
            key,
            launch,
            None,
            arrival_min,
            req_hold,
            arrival_min - req_hold,
            launch_lat,
            0.0,
            "min",
            crpr,
            hold_fb,
        )

    fp_reruns = 0
    max_reruns = int(sta_cfg.get("false_path_reruns", 8))
    if false_masked:
        by_launch: Dict[str, List[str]] = defaultdict(list)
        for ep, launch in false_masked.items():
            by_launch[launch].append(ep)
        for launch, eps in sorted(by_launch.items()):
            if _depth >= 3 or fp_reruns >= max_reruns:
                # Budget exhausted: report pessimistically rather than hide.
                break
            fp_reruns += 1
            sub_res = run_sta(
                design,
                config,
                clock_period_ns=clock_period_ns,
                _exclude_launch=exclude_launch | {launch},
                _depth=_depth + 1,
            )
            wanted = set(eps)
            for row in sub_res.get("_rows", []):
                if row["endpoint"] in wanted and row["arrival_ns"] > -1e8 and row["arrival_ns"] < 1e8:
                    row = dict(row)
                    row["false_path_excluded"] = sorted(exclude_launch | {launch})
                    (setup_eps if row["check"] in ("setup", "recovery") else hold_eps).append(row)
            for ep in eps:
                false_masked.pop(ep, None)
    fp_unresolved = len(false_masked)
    for ep in false_masked:
        # Re-timing budget exhausted: keep the (pessimistic) rows, flagged.
        for row in masked_rows.get(ep, []):
            row["false_path_pessimistic"] = True
            (setup_eps if row["check"] in ("setup", "recovery") else hold_eps).append(row)

    if not setup_eps:
        max_at = max(at_max.values()) if at_max else 0.0
        min_at = min(at_min.values()) if at_min else 0.0
        setup_eps.append(
            {
                "check": "setup",
                "endpoint": "max_arrival",
                "arrival_ns": max_at,
                "required_ns": clock_period_ns - setup_fb - uncertainty,
                "slack_ns": clock_period_ns - setup_fb - uncertainty - max_at,
                "launch_latency_ns": 0.0,
                "capture_latency_ns": 0.0,
                "path_sense": "max",
                "crpr_ns": 0.0,
            }
        )
        hold_eps.append(
            {
                "check": "hold",
                "endpoint": "min_arrival",
                "arrival_ns": min_at,
                "required_ns": hold_fb,
                "slack_ns": min_at - hold_fb,
                "launch_latency_ns": 0.0,
                "capture_latency_ns": 0.0,
                "path_sense": "min",
                "crpr_ns": 0.0,
            }
        )

    setup_eps.sort(key=lambda s: s["slack_ns"])
    hold_eps.sort(key=lambda s: s["slack_ns"])
    setup_wns = min(s["slack_ns"] for s in setup_eps)
    setup_tns = sum(s["slack_ns"] for s in setup_eps if s["slack_ns"] < 0)
    hold_wns = min(s["slack_ns"] for s in hold_eps)
    hold_tns = sum(s["slack_ns"] for s in hold_eps if s["slack_ns"] < 0)

    critical_path: Dict[str, Any] = {}
    if setup_eps:
        worst = setup_eps[0]
        ep = worst["endpoint"]
        if "/" in ep and not ep.startswith("max_"):
            inst, pin = ep.rsplit("/", 1)
            if ep.startswith("PORT:"):
                parts = ep.split("/")
                pkey = (parts[0], parts[1] if len(parts) > 1 else "PAD")
            else:
                pkey = (inst, pin)
            detail = _trace_path_detail(pkey)
            critical_path = {
                "endpoint": ep,
                "slack_ns": worst["slack_ns"],
                "arrival_ns": worst["arrival_ns"],
                "pins": [r["pin"] for r in detail],
                "stages": detail,
                "cell_delay_ns": sum(r["cell_delay_ns"] for r in detail),
                "net_delay_ns": sum(r["net_delay_ns"] for r in detail),
                "crpr_ns": float(worst.get("crpr_ns") or 0.0),
                "path_sense": worst.get("path_sense"),
            }

    drv = _drv_checks(design, config, loads, slew, lib_ss) if _depth == 0 else {}

    corners_loaded = sorted(
        k for k, v in (design.library.get("corners") or {}).items() if v
    )
    endpoints = setup_eps[:25] + hold_eps[:25]
    return {
        "corner": corner,
        "corners_loaded": corners_loaded,
        "clock_period_ns": clock_period_ns,
        "setup_ns": setup_fb,
        "hold_ns": hold_fb,
        "uncertainty_ns": uncertainty,
        "wire_model": wire_model,
        "rc_min_scale": rc_min,
        "rc_max_scale": rc_max,
        "loops_broken": loops_broken,
        "use_crpr": use_crpr,
        "use_ceff": use_ceff,
        "sdc": {
            "clocks": len(sdc.get("clocks") or []),
            "false_paths": len(sdc.get("false_paths") or []),
            "multicycle": len(sdc.get("multicycle") or []),
            "input_delays": len(sdc.get("input_delays") or []),
            "output_delays": len(sdc.get("output_delays") or []),
        },
        "cts_latency": cts_summary,
        "critical_path": critical_path,
        "setup_wns_ps": setup_wns * 1000.0,
        "setup_tns_ps": setup_tns * 1000.0,
        "hold_wns_ps": hold_wns * 1000.0,
        "hold_tns_ps": hold_tns * 1000.0,
        "wns_ps": setup_wns * 1000.0,
        "tns_ps": setup_tns * 1000.0,
        "endpoints": endpoints,
        "summary": {
            "setup_endpoints": len(setup_eps),
            "hold_endpoints": len(hold_eps),
            "setup_failing": sum(1 for s in setup_eps if s["slack_ns"] < 0),
            "hold_failing": sum(1 for s in hold_eps if s["slack_ns"] < 0),
        },
        "num_at_points": len(at_max),
        "drv": drv,
        "false_path_reruns": fp_reruns,
        "false_path_unresolved": fp_unresolved,
        **({"_rows": setup_eps + hold_eps} if _depth > 0 else {}),
    }


def _drv_checks(
    design: DesignObject,
    config: Dict[str, Any],
    loads: Dict[str, float],
    slew: Dict[PinKey, float],
    lib_ss: Dict[str, Any],
) -> Dict[str, Any]:
    """Design-rule (DRV) checks: max_transition, max_capacitance, max_fanout.

    Limits come from the ss liberty (``max_transition`` per pin, library
    default 1.5 ns; ``max_capacitance`` per output pin). Slews are the worst
    late slews the setup analysis propagated; loads are pin + wire caps.
    """
    sta_cfg = config.get("sta", {}) or {}
    max_fo = sta_cfg.get("max_fanout")
    if max_fo is None:
        max_fo = (config.get("opt", {}) or {}).get("max_fanout")
    defaults = design.library.get("defaults") or {}
    default_tran = float(defaults.get("max_transition") or 1.5)
    lib = design.library.get("cells", {})

    def pin_info(inst: str, pin: str) -> dict:
        ct = design.cells.get(inst, {}).get("cell_type", "")
        return (lib_ss.get(ct) or lib.get(ct) or {}).get("pins", {}).get(pin, {}) or {}

    slew_v: List[Dict[str, Any]] = []
    worst_slew = 0.0
    for (inst, pin), sv in slew.items():
        if str(inst).startswith("PORT:") or inst not in design.cells:
            continue
        lim = pin_info(inst, pin).get("max_transition")
        lim = float(lim) if lim is not None else default_tran
        worst_slew = max(worst_slew, float(sv))
        if sv > lim:
            slew_v.append({"pin": f"{inst}/{pin}", "slew_ns": round(float(sv), 4), "limit_ns": lim})
    cap_v: List[Dict[str, Any]] = []
    fo_v: List[Dict[str, Any]] = []
    worst_fo = 0
    for net, ninfo in design.nets.items():
        drv = ninfo.get("driver")
        if not drv or str(drv[0]).startswith("PORT:") or drv[0] not in design.cells:
            continue
        fo = sum(1 for p in ninfo.get("pins", []) if tuple(p) != tuple(drv))
        worst_fo = max(worst_fo, fo)
        if max_fo is not None and fo > int(max_fo):
            fo_v.append({"net": net, "fanout": fo, "limit": int(max_fo)})
        mc = pin_info(drv[0], drv[1]).get("max_capacitance")
        load = float(loads.get(net, 0.0))
        if mc is not None and load > float(mc):
            cap_v.append({"net": net, "load_pf": round(load, 5), "limit_pf": float(mc)})
    slew_v.sort(key=lambda r: r["limit_ns"] - r["slew_ns"])
    cap_v.sort(key=lambda r: r["limit_pf"] - r["load_pf"])
    fo_v.sort(key=lambda r: -r["fanout"])
    return {
        "max_slew_violations": len(slew_v),
        "max_cap_violations": len(cap_v),
        "max_fanout_violations": len(fo_v),
        "worst_slew_ns": round(worst_slew, 4),
        "max_fanout": worst_fo,
        "max_fanout_limit": None if max_fo is None else int(max_fo),
        "slew": slew_v[:25],
        "cap": cap_v[:25],
        "fanout": fo_v[:25],
    }
