"""TritonCTS-inspired clustered buffered clock tree synthesis."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

from pnr_tool.algorithms.base import ClockOptAlgorithm
from pnr_tool.algorithms.legalize import RowLegalizer
from pnr_tool.algorithms.rows import orientation_for_y
from pnr_tool.design.object import DesignObject

_CLOCK_PIN_NAMES = frozenset({"CLK", "CK", "CLK_N", "GCLK", "GATE"})
_BUFFER_HINTS = ("clkbuf", "clkinv", "buf_", "inv_", "clkdlybuf")

Sink = Tuple[str, str]  # (inst, pin)
Node = Union[Sink, str]  # sink pin or buffer instance name


def _lib_cell(design: DesignObject, inst: str) -> Dict[str, Any]:
    ctype = design.cells.get(inst, {}).get("cell_type", "")
    return design.library.get("cells", {}).get(ctype, {})


def _is_clock_pin(design: DesignObject, inst: str, pin: str) -> bool:
    if inst.startswith("PORT:") or inst not in design.cells:
        return False
    pinfo = _lib_cell(design, inst).get("pins", {}).get(pin, {})
    return bool(pinfo.get("is_clock")) or pin.upper() in _CLOCK_PIN_NAMES


def _is_buffer_like(design: DesignObject, inst: str) -> bool:
    ctype = design.cells.get(inst, {}).get("cell_type", "")
    if not any(hint in ctype for hint in _BUFFER_HINTS):
        return False
    pins = _lib_cell(design, inst).get("pins", {})
    inputs = [p for p, i in pins.items() if i.get("direction") == "input"]
    outputs = [p for p, i in pins.items() if i.get("direction") == "output"]
    return len(inputs) == 1 and len(outputs) == 1


def find_clock_roots(design: DesignObject) -> Dict[str, Dict[str, Any]]:
    """Trace every clock sink pin back to the net that feeds the clock tree."""
    roots: Dict[str, Dict[str, Any]] = {}
    resolved: Dict[str, Optional[Tuple[str, Tuple[str, ...]]]] = {}

    for net, ninfo in design.nets.items():
        sinks = [(i, p) for i, p in ninfo.get("pins", []) if _is_clock_pin(design, i, p)]
        if not sinks:
            continue
        found = _walk_to_root(design, net, resolved)
        if found is None:
            continue
        root_net, buffers = found
        entry = roots.setdefault(root_net, {"sinks": [], "existing_buffers": []})
        entry["sinks"].extend(sinks)
        for b in buffers:
            if b not in entry["existing_buffers"]:
                entry["existing_buffers"].append(b)
    return roots


def _walk_to_root(
    design: DesignObject,
    net: str,
    memo: Dict[str, Optional[Tuple[str, Tuple[str, ...]]]],
) -> Optional[Tuple[str, Tuple[str, ...]]]:
    chain: List[str] = []
    path: List[str] = []
    cur = net
    result: Optional[Tuple[str, Tuple[str, ...]]] = None
    while True:
        if cur in memo:
            cached = memo[cur]
            result = None if cached is None else (cached[0], tuple(chain) + cached[1])
            break
        if cur in path:
            break
        path.append(cur)
        driver = design.nets.get(cur, {}).get("driver")
        if not driver:
            result = (cur, tuple(chain))
            break
        d_inst = driver[0]
        if str(d_inst).startswith("PORT:") or not _is_buffer_like(design, d_inst):
            result = (cur, tuple(chain))
            break
        pins = _lib_cell(design, d_inst).get("pins", {})
        in_net = next(
            (
                n
                for p, n in design.cells[d_inst].get("pins", {}).items()
                if pins.get(p, {}).get("direction") == "input"
            ),
            None,
        )
        if in_net is None or in_net == cur:
            result = (cur, tuple(chain))
            break
        chain.append(d_inst)
        cur = in_net

    for depth, visited in enumerate(path):
        memo[visited] = None if result is None else (result[0], result[1][depth:])
    return result


class HTreeClockOpt(ClockOptAlgorithm):
    """TritonCTS-inspired recursive median clustering with bottom-up buffers."""

    def execute(self, design: DesignObject, config: Dict[str, Any]) -> Dict[str, Any]:
        cts_cfg = config.get("cts", {})
        max_fanout = max(2, int(cts_cfg.get("max_fanout", 16)))
        max_levels = max(1, int(cts_cfg.get("max_levels", 10)))
        # Above the leaves a small branching factor keeps every buffer's
        # children close together (H-tree like), so upper-level wire delays
        # match; the leaves use the full max_fanout.
        branch_fanout = max(2, int(cts_cfg.get("branch_fanout", 4)))
        buf_type = cts_cfg.get("buffer_cell") or self._pick_buffer(design)
        buf_lib = design.library.get("cells", {}).get(buf_type, {})
        buf_w = float(buf_lib.get("width", 1.38))
        buf_h = float(buf_lib.get("height", 2.72))
        out_pin = next(
            (p for p, i in buf_lib.get("pins", {}).items() if i.get("direction") == "output"),
            "X",
        )
        in_pin = next(
            (
                p
                for p, i in buf_lib.get("pins", {}).items()
                if i.get("direction") == "input" and not i.get("is_clock")
            ),
            "A",
        )

        roots = find_clock_roots(design)
        new_buffers: Dict[str, Any] = {}
        clock_out: Dict[str, Any] = {}
        if not roots:
            return {"new_buffers": {}, "clock_nets": {}}

        place_cfg = config.get("placement", {})
        row_h = max(
            float(place_cfg.get("row_height_um", design.tech.get("site_height_um", 2.72))),
            buf_h,
        )
        spacing = float(place_cfg.get("cell_spacing_um", 0.0))
        legalizer = RowLegalizer.from_instances(
            design.instances,
            design.die_area,
            row_h,
            spacing=spacing,
            site_width=float(design.tech.get("site_width_um", 0.46)),
        )
        die = design.die_area
        row_h_cts = row_h

        rebuild = bool(cts_cfg.get("rebuild_existing", True))
        removed_existing = 0
        for ci, (clk, info) in enumerate(sorted(roots.items())):
            sinks = [(i, p) for i, p in info["sinks"] if i in design.instances]
            existing = info["existing_buffers"]
            if existing and sinks and rebuild:
                # A netlist from an earlier CTS run (e.g. OpenLane final GL):
                # its buffers sit wherever placement put them, so tear the old
                # tree down and build one for this placement.
                removed_existing += _remove_clock_buffers(design, clk, existing, sinks, legalizer)
                existing = []
            if existing or not sinks:
                clock_out[clk] = {
                    "root": existing[-1] if existing else None,
                    "levels": [],
                    "sinks": {clk: [i for i, _p in sinks]},
                    "pre_existing_buffers": len(existing),
                    "tree_depth": 0,
                }
                continue

            # Coordinates for sinks (and later for inserted buffers)
            xy: Dict[Node, Tuple[float, float]] = {
                (inst, pin): (
                    float(design.instances[inst]["x"])
                    + 0.5 * float(design.instances[inst].get("width", 0.0)),
                    float(design.instances[inst]["y"])
                    + 0.5 * float(design.instances[inst].get("height", 0.0)),
                )
                for inst, pin in sinks
            }

            # Bottom-up: leaf clusters → parent buffers → single root
            current: List[Node] = list(sinks)
            levels: List[dict] = []
            assignments: Dict[str, List[str]] = {}
            level = 0
            root_name: Optional[str] = None

            while True:
                fo = max_fanout if level == 0 else branch_fanout
                clusters = _cluster_nodes(current, xy, fo, max_levels)
                # If everything fits under one driver and we're at top, attach to clk
                if len(clusters) == 1 and (len(current) <= fo or level >= max_levels - 1):
                    members = clusters[0]["nodes"]
                    cx, cy = clusters[0]["xy"]
                    root_name = f"CTS_ROOT_{ci}"
                    mid_net = f"{clk}_cts_root"
                    rx, ry = legalizer.reserve(buf_w, cx, cy)
                    self._add_buffer(
                        design,
                        root_name,
                        buf_type,
                        rx,
                        ry,
                        buf_w,
                        buf_h,
                        in_pin,
                        clk,
                        out_pin,
                        mid_net,
                    )
                    new_buffers[root_name] = {
                        "cell_type": buf_type,
                        "x": rx,
                        "y": ry,
                        "orientation": orientation_for_y(ry, die[1], row_h_cts),
                        "drives": mid_net,
                        "level": level,
                    }
                    levels.append(
                        {"buffer": root_name, "net": mid_net, "xy": (rx, ry), "level": level}
                    )
                    sink_names: List[str] = []
                    for node in members:
                        if isinstance(node, tuple):
                            inst, pin = node
                            _rewire_pin(design, clk, mid_net, inst, pin)
                            sink_names.append(inst)
                        else:
                            # Parent of an intermediate buffer: rewire its input to mid_net
                            _rewire_buffer_input(design, node, in_pin, mid_net)
                            sink_names.append(node)
                    assignments[mid_net] = sink_names
                    break

                # Insert one buffer per cluster; those become next level's nodes
                next_nodes: List[Node] = []
                for li, cluster in enumerate(clusters):
                    members = cluster["nodes"]
                    cx, cy = cluster["xy"]
                    bname = f"CTS_{ci}_L{level}_{li}"
                    net_out = f"{clk}_cts_L{level}_{li}"
                    bx, by = legalizer.reserve(buf_w, cx, cy)
                    # Input net is temporary; parent level will rewire it
                    temp_in = f"{clk}_cts_tmp_L{level}_{li}"
                    self._add_buffer(
                        design,
                        bname,
                        buf_type,
                        bx,
                        by,
                        buf_w,
                        buf_h,
                        in_pin,
                        temp_in,
                        out_pin,
                        net_out,
                    )
                    new_buffers[bname] = {
                        "cell_type": buf_type,
                        "x": bx,
                        "y": by,
                        "orientation": orientation_for_y(by, die[1], row_h_cts),
                        "drives": net_out,
                        "level": level,
                    }
                    levels.append(
                        {"buffer": bname, "net": net_out, "xy": (bx, by), "level": level}
                    )
                    sink_names = []
                    for node in members:
                        if isinstance(node, tuple):
                            inst, pin = node
                            _rewire_pin(design, clk, net_out, inst, pin)
                            sink_names.append(inst)
                        else:
                            _rewire_buffer_input(design, node, in_pin, net_out)
                            sink_names.append(node)
                    assignments[net_out] = sink_names
                    xy[bname] = (bx + 0.5 * buf_w, by + 0.5 * buf_h)
                    next_nodes.append(bname)

                current = next_nodes
                level += 1
                if level >= max_levels:
                    # Force a root over remaining nodes
                    cx = sum(xy[n][0] for n in current) / len(current)
                    cy = sum(xy[n][1] for n in current) / len(current)
                    root_name = f"CTS_ROOT_{ci}"
                    mid_net = f"{clk}_cts_root"
                    rx, ry = legalizer.reserve(buf_w, cx, cy)
                    self._add_buffer(
                        design,
                        root_name,
                        buf_type,
                        rx,
                        ry,
                        buf_w,
                        buf_h,
                        in_pin,
                        clk,
                        out_pin,
                        mid_net,
                    )
                    new_buffers[root_name] = {
                        "cell_type": buf_type,
                        "x": rx,
                        "y": ry,
                        "orientation": orientation_for_y(ry, die[1], row_h_cts),
                        "drives": mid_net,
                        "level": level,
                    }
                    levels.append(
                        {"buffer": root_name, "net": mid_net, "xy": (rx, ry), "level": level}
                    )
                    for node in current:
                        _rewire_buffer_input(design, str(node), in_pin, mid_net)
                    assignments[mid_net] = [str(n) for n in current]
                    break

            if bool(cts_cfg.get("balance", True)):
                bal = _balance_tree(design, assignments, buf_type, legalizer,
                                    rounds=int(cts_cfg.get("balance_rounds", 3)))
            else:
                bal = {}
            clock_out[clk] = {
                "balance": bal,
                "root": root_name,
                "levels": levels,
                "sinks": assignments,
                "pre_existing_buffers": 0,
                "max_fanout": max_fanout,
                "tree_depth": level + 1,
                "num_buffers": sum(
                    1 for k in new_buffers if k.startswith(f"CTS_{ci}_") or k == f"CTS_ROOT_{ci}"
                ),
            }

        for bname, binfo in new_buffers.items():
            if bname in design.instances and bname in design.cells:
                inst = design.instances[bname]
                binfo.update({"cell_type": design.cells[bname]["cell_type"], "x": float(inst["x"]),
                              "y": float(inst["y"]), "orientation": inst.get("orientation", binfo.get("orientation"))})
        design.die_area = legalizer.die_area
        design.meta["cts_overflow_buffers"] = legalizer.overflow
        design.meta["cts_removed_existing_buffers"] = removed_existing
        skews = [v.get("balance", {}).get("skew_after_ns") for v in clock_out.values()]
        skews = [float(x) for x in skews if x is not None]
        if skews:
            design.meta["cts_estimated_skew_ns"] = round(max(skews), 4)
        return {"new_buffers": new_buffers, "clock_nets": clock_out}

    @staticmethod
    def _pick_buffer(design: DesignObject) -> str:
        buf_type = design.tech.get("default_clock_buffer", "sky130_fd_sc_hd__clkbuf_4")
        if buf_type in design.library.get("cells", {}):
            return buf_type
        for name in design.library.get("cells", {}):
            if "clkbuf" in name or name.endswith("__buf_2"):
                return name
        return buf_type

    @staticmethod
    def _add_buffer(
        design: DesignObject,
        name: str,
        buf_type: str,
        x: float,
        y: float,
        width: float,
        height: float,
        in_pin: str,
        in_net: str,
        out_pin: str,
        out_net: str,
    ) -> None:
        design.instances[name] = {
            "x": float(x),
            "y": float(y),
            "orientation": orientation_for_y(
                float(y), float(design.die_area[1]), float(height) or 2.72
            ),
            "is_fixed": True,
            "width": width,
            "height": height,
        }
        design.cells[name] = {"cell_type": buf_type, "pins": {in_pin: in_net, out_pin: out_net}}
        _add_pin(design, in_net, name, in_pin)
        _add_pin(design, out_net, name, out_pin)


def _cluster_nodes(
    nodes: List[Node],
    xy: Dict[Node, Tuple[float, float]],
    max_fanout: int,
    max_levels: int,
) -> List[Dict[str, Any]]:
    """Split ``nodes`` into ceil(N / max_fanout) clusters of equal size.

    Recursive bisection along the longer side of each group's bounding box,
    with the cut placed so both halves get a whole number of clusters. Equal
    cluster sizes give every driver about the same load, and cutting the long
    side keeps clusters compact, so leaf wire delays match too.
    """

    def centroid(group: List[Node]) -> Tuple[float, float]:
        # centre of the bounding box: minimizes the longest driver->sink wire
        xs = [xy[s][0] for s in group]
        ys = [xy[s][1] for s in group]
        return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2

    def split(group: List[Node], k: int, depth: int) -> List[Dict[str, Any]]:
        if k <= 1 or len(group) <= 1 or depth > 4 * max_levels + 16:
            return [{"nodes": group, "xy": centroid(group)}]
        xs = [xy[s][0] for s in group]
        ys = [xy[s][1] for s in group]
        axis = 0 if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else 1
        ordered = sorted(group, key=lambda s: (xy[s][axis], xy[s][1 - axis]))
        k1 = k // 2
        cut = int(round(len(ordered) * k1 / k))
        cut = min(max(cut, 1), len(ordered) - 1)
        return split(ordered[:cut], k1, depth + 1) + split(ordered[cut:], k - k1, depth + 1)

    if not nodes:
        return []
    k = max(1, -(-len(nodes) // max_fanout))
    return split(list(nodes), k, 1)


def _remove_clock_buffers(
    design: DesignObject,
    root_net: str,
    buffers: List[str],
    sinks: List[Sink],
    legalizer: "RowLegalizer",
) -> int:
    """Delete an existing clock buffer tree and hang every sink on ``root_net``."""
    bufset = set(buffers)
    for inst, pin in sinks:
        old = (design.cells.get(inst, {}).get("pins") or {}).get(pin)
        if old and old != root_net:
            _rewire_pin(design, old, root_net, inst, pin)
    removed = 0
    for b in buffers:
        cell = design.cells.get(b)
        if cell is None:
            continue
        for _pin, net in (cell.get("pins") or {}).items():
            ninfo = design.nets.get(net)
            if ninfo is None:
                continue
            ninfo["pins"] = [p for p in ninfo["pins"] if p[0] != b]
            if ninfo.get("driver") and ninfo["driver"][0] == b:
                ninfo["driver"] = None
                ninfo["drivers"] = []
            if net != root_net and not any(p[0] not in bufset for p in ninfo["pins"]):
                del design.nets[net]
        inst = design.instances.pop(b, None)
        if inst is not None:
            legalizer.release(float(inst["x"]), float(inst["y"]), float(inst.get("width", 0.0)))
        del design.cells[b]
        removed += 1
    return removed


def _ensure_net(design: DesignObject, net: str) -> dict:
    return design.nets.setdefault(net, {"pins": [], "drivers": [], "driver": None})


def _add_pin(design: DesignObject, net: str, inst: str, pin: str) -> None:
    ninfo = _ensure_net(design, net)
    if (inst, pin) not in ninfo["pins"]:
        ninfo["pins"].append((inst, pin))


def _rewire_pin(design: DesignObject, old_net: str, new_net: str, inst: str, pin: str) -> None:
    old = design.nets.get(old_net)
    if old is not None:
        old["pins"] = [p for p in old["pins"] if tuple(p) != (inst, pin)]
    if inst in design.cells:
        design.cells[inst].setdefault("pins", {})[pin] = new_net
    _add_pin(design, new_net, inst, pin)


def _rewire_buffer_input(design: DesignObject, buf: str, in_pin: str, new_net: str) -> None:
    """Point a CTS buffer's input pin at ``new_net``, removing any prior attachment."""
    cell = design.cells.get(buf)
    if cell is None:
        return
    pins = cell.setdefault("pins", {})
    old_net = pins.get(in_pin)
    if old_net and old_net in design.nets:
        design.nets[old_net]["pins"] = [
            p for p in design.nets[old_net]["pins"] if tuple(p) != (buf, in_pin)
        ]
        if (
            not design.nets[old_net]["pins"]
            and not design.nets[old_net].get("driver")
            and "_cts_tmp_" in str(old_net)
        ):
            del design.nets[old_net]
    pins[in_pin] = new_net
    _add_pin(design, new_net, buf, in_pin)


def _clkbuf_family(design: DesignObject, buf_type: str) -> List[str]:
    """Drive-strength variants of ``buf_type`` present in the library, weakest first."""
    lib = design.library.get("cells", {})
    base = buf_type.rsplit("_", 1)[0] if buf_type.rsplit("_", 1)[-1].isdigit() else buf_type
    fam = [name for name in lib if name.rsplit("_", 1)[0] == base and name.rsplit("_", 1)[-1].isdigit()]
    fam.sort(key=lambda n: int(n.rsplit("_", 1)[-1]))
    return fam or [buf_type]


def _est_clock_loads(design: DesignObject, nets: List[str]) -> Dict[str, float]:
    """Pin caps + HPWL wire cap (pF) for clock nets before routing."""
    from pnr_tool.checkers.sta import _pin_cap, _pin_xy
    from pnr_tool.pdk.tech import layer_rc_per_um

    _r, c_per = layer_rc_per_um(design.tech, "met2")
    out: Dict[str, float] = {}
    for net in nets:
        pins = design.nets.get(net, {}).get("pins", [])
        cap = sum(_pin_cap(design, i, p) for i, p in pins)
        pts = [xy for xy in (_pin_xy(design, i, p) for i, p in pins) if xy is not None]
        if len(pts) >= 2:
            hp = (max(p[0] for p in pts) - min(p[0] for p in pts)) + (max(p[1] for p in pts) - min(p[1] for p in pts))
            cap += c_per * hp * 1.2 * 1e12
        out[net] = cap
    return out


def _balance_leaf_buffers(design: DesignObject, assignments: Dict[str, List[str]], buf_type: str) -> Dict[str, Any]:
    """Size leaf clock buffers so every leaf's sinks see about the same arrival.

    The slowest leaf (after giving it the strongest buffer) sets the target;
    every other leaf takes the drive strength whose arrival lands closest to
    it. Skew is estimated with the STA's propagated-clock walk on placement
    wire estimates, before and after.
    """
    from pnr_tool.checkers.sta import _propagated_clock
    from pnr_tool.pdk.lib_parser import lookup_cell_delay

    fam = _clkbuf_family(design, buf_type)
    lib = design.library.get("cells", {})
    leaves = [
        net for net, members in assignments.items()
        if members and all(m in design.cells and not m.startswith("CTS_") for m in members)
    ]
    loads = _est_clock_loads(design, list(assignments))

    def skew() -> float:
        lat = _propagated_clock(design, loads)["lat"]
        vals = [lat[m] for net in assignments for m in assignments[net] if m in lat]
        return float(max(vals) - min(vals)) if vals else 0.0

    before = skew()
    if len(fam) < 2 or len(leaves) < 2:
        return {"skew_before_ns": round(before, 4), "skew_after_ns": round(before, 4), "resized": 0}
    lat_net = {}
    prop = _propagated_clock(design, loads)
    # arrival at each leaf buffer's input = arrival of its sinks minus its own stage
    drv_of = {net: design.nets.get(net, {}).get("driver") for net in leaves}
    options: Dict[str, List[Tuple[float, str]]] = {}
    for net in leaves:
        drv = drv_of[net]
        if not drv:
            continue
        buf = drv[0]
        members = assignments[net]
        cur = design.cells[buf]["cell_type"]
        cur_cell = lib.get(cur, {})
        in_pin = next((p for p, i in cur_cell.get("pins", {}).items() if i.get("direction") == "input"), "A")
        out_pin = drv[1]
        d_cur, _ = lookup_cell_delay(cur_cell, in_pin, out_pin, 0.08, loads.get(net, 0.01), "rise")
        sink_lat = max(prop["lat"].get(m, 0.0) for m in members)
        base = sink_lat - d_cur
        opts = []
        for name in fam:
            d, _ = lookup_cell_delay(lib.get(name, {}), in_pin, out_pin, 0.08, loads.get(net, 0.01), "rise")
            opts.append((base + d, name))
        options[buf] = opts
        lat_net[buf] = sink_lat
    if not options:
        return {"skew_before_ns": round(before, 4), "skew_after_ns": round(before, 4), "resized": 0}
    target = max(min(a for a, _n in opts) for opts in options.values())
    resized = 0
    for buf, opts in options.items():
        best = min(opts, key=lambda t: (abs(t[0] - target), fam.index(t[1])))
        if best[1] != design.cells[buf]["cell_type"]:
            new = best[1]
            w = float(lib.get(new, {}).get("width", design.instances[buf].get("width", 1.38)))
            old_w = float(design.instances[buf].get("width", w))
            if w <= old_w + 1e-9 or _fits(design, buf, w):
                design.cells[buf]["cell_type"] = new
                design.instances[buf]["width"] = w
                resized += 1
    after = skew()
    return {"skew_before_ns": round(before, 4), "skew_after_ns": round(after, 4), "resized": resized}


def _balance_tree(
    design: DesignObject,
    assignments: Dict[str, List[str]],
    buf_type: str,
    legalizer: "RowLegalizer",
    rounds: int = 3,
) -> Dict[str, Any]:
    """Size clock buffers level by level so all subtrees arrive together.

    Each round walks the tree from the root's children down to the leaves.
    For every buffer it estimates the arrival of its subtree's sinks with each
    drive strength of the buffer family (delay change at the buffer's real
    input slew and load) and picks the one closest to the level's target (the
    median subtree arrival, which upsizes late subtrees and downsizes early
    ones). Arrivals are re-propagated after each level. A wider cell that no
    longer fits in place is moved to the nearest free slot. The best tree seen
    (by skew) is kept.
    """
    from pnr_tool.checkers.sta import _propagated_clock
    from pnr_tool.pdk.lib_parser import lookup_cell_delay

    from pnr_tool.design.graph import infer_drivers

    # new buffer outputs are not yet recorded as net drivers
    infer_drivers(design)
    fam = _clkbuf_family(design, buf_type)
    lib = design.library.get("cells", {})
    nets = list(assignments)
    drv = {net: (design.nets.get(net, {}).get("driver") or (None, None)) for net in nets}
    buf_net = {d[0]: net for net, d in drv.items() if d[0]}
    children: Dict[str, List[str]] = {
        b: [m for m in assignments[net] if m in buf_net] for b, net in buf_net.items()
    }
    sinks_of: Dict[str, List[str]] = {}

    def collect(b: str) -> List[str]:
        if b in sinks_of:
            return sinks_of[b]
        out = [m for m in assignments[buf_net[b]] if m not in buf_net]
        for c in children[b]:
            out.extend(collect(c))
        sinks_of[b] = out
        return out

    for b in buf_net:
        collect(b)
    # levels from the top: depth = number of buffer ancestors
    parent = {c: b for b, cs in children.items() for c in cs}
    depth: Dict[str, int] = {}
    for b in buf_net:
        d, cur = 0, b
        while cur in parent:
            cur = parent[cur]
            d += 1
        depth[b] = d
    max_depth = max(depth.values()) if depth else 0

    def state() -> Tuple[float, Dict[str, Any]]:
        loads = _est_clock_loads(design, nets)
        prop = _propagated_clock(design, loads)
        vals = [prop["lat"][m] for b in buf_net for m in sinks_of[b] if m in prop["lat"]]
        sk = float(max(vals) - min(vals)) if vals else 0.0
        return sk, {"prop": prop, "loads": loads}

    def snapshot() -> Dict[str, Tuple[str, float, float, float]]:
        return {b: (design.cells[b]["cell_type"], float(design.instances[b]["x"]),
                    float(design.instances[b]["y"]), float(design.instances[b].get("width", 0.0)))
                for b in buf_net}

    before, st = state()
    best_skew, best_snap = before, snapshot()
    if len(fam) < 2 or len(buf_net) < 2:
        return {"skew_before_ns": round(before, 4), "skew_after_ns": round(before, 4), "resized": 0}
    resized = 0
    for _r in range(max(1, rounds)):
        for lvl in range(1, max_depth + 1) if max_depth >= 1 else [0]:
            group = [b for b, d in depth.items() if d == lvl]
            if len(group) < 2:
                continue
            prop, loads = st["prop"], st["loads"]
            lat = prop["lat"]
            sub = {}
            for b in group:
                v = [lat[m] for m in sinks_of[b] if m in lat]
                if v:
                    sub[b] = (max(v) + min(v)) / 2
            if len(sub) < 2:
                continue
            target = sorted(sub.values())[len(sub) // 2]
            changed = False
            for b, arr_now in sub.items():
                cur = design.cells[b]["cell_type"]
                cell = lib.get(cur, {})
                pins = cell.get("pins", {})
                in_pin = next((p for p, i in pins.items() if i.get("direction") == "input"), "A")
                out_pin = next((p for p, i in pins.items() if i.get("direction") == "output"), "X")
                in_net = design.cells[b]["pins"].get(in_pin)
                s_in = 0.08
                load = loads.get(buf_net[b], 0.01)
                d_cur, _ = lookup_cell_delay(cell, in_pin, out_pin, s_in, load, "rise")
                opts = []
                for name in fam:
                    d, _ = lookup_cell_delay(lib.get(name, {}), in_pin, out_pin, s_in, load, "rise")
                    opts.append((abs(arr_now + d - d_cur - target), fam.index(name), name))
                _cost, _i, pick = min(opts)
                if pick != cur and _resize_buffer(design, b, pick, legalizer):
                    resized += 1
                    changed = True
            if changed:
                sk, st = state()
                if sk < best_skew - 1e-6:
                    best_skew, best_snap = sk, snapshot()
    # restore the best tree seen
    cur_snap = snapshot()
    if cur_snap != best_snap:
        for b, (ct, x, y, w) in best_snap.items():
            if cur_snap[b] != (ct, x, y, w):
                ox, oy, ow = cur_snap[b][1], cur_snap[b][2], cur_snap[b][3]
                legalizer.release(ox, oy, ow)
                legalizer.occupy(x, y, w)
                design.cells[b]["cell_type"] = ct
                design.instances[b].update({"x": x, "y": y, "width": w,
                                            "orientation": orientation_for_y(y, float(design.die_area[1]), float(design.instances[b].get("height", 2.72)) or 2.72)})
    after, _ = state()
    return {"skew_before_ns": round(before, 4), "skew_after_ns": round(after, 4), "resized": resized}


def _resize_buffer(design: DesignObject, buf: str, new_type: str, legalizer: "RowLegalizer") -> bool:
    """Swap ``buf`` to ``new_type``; move it to the nearest free slot if it no longer fits."""
    lib = design.library.get("cells", {})
    inst = design.instances[buf]
    w_new = float(lib.get(new_type, {}).get("width", inst.get("width", 1.38)))
    x, y, w_old = float(inst["x"]), float(inst["y"]), float(inst.get("width", w_new))
    legalizer.release(x, y, w_old)
    if w_new <= w_old + 1e-9 or legalizer.is_free(x, y, w_new):
        legalizer.occupy(x, y, w_new)
        nx, ny = x, y
    else:
        cx = x + w_old / 2 - w_new / 2
        nx, ny = legalizer.reserve(w_new, cx, y)
        if abs(nx - x) + abs(ny - y) > 20.0:  # too far: keep the old size
            legalizer.release(nx, ny, w_new)
            legalizer.occupy(x, y, w_old)
            return False
    design.cells[buf]["cell_type"] = new_type
    inst.update({"x": nx, "y": ny, "width": w_new,
                 "orientation": orientation_for_y(ny, float(design.die_area[1]), float(inst.get("height", 2.72)) or 2.72)})
    return True


def _fits(design: DesignObject, buf: str, new_w: float) -> bool:
    """Would ``buf`` widened to ``new_w`` stay clear of its row neighbours and the die?"""
    inst = design.instances[buf]
    x, y = float(inst["x"]), float(inst["y"])
    if x + new_w > float(design.die_area[2]) + 1e-9:
        return False
    for name, other in design.instances.items():
        if name == buf or abs(float(other["y"]) - y) > 1e-6:
            continue
        ox = float(other["x"])
        if ox < x + new_w - 1e-9 and x < ox + float(other.get("width", 0.0)) - 1e-9:
            return False
    return True
