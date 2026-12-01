"""FastRoute-inspired global router: pattern route, then overflow maze repair."""

from __future__ import annotations

import heapq
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from pnr_tool.algorithms.base import RoutingAlgorithm
from pnr_tool.algorithms.detail_route import add_pin_stubs
from pnr_tool.algorithms.floorplan import assign_port_positions
from pnr_tool.algorithms.pins import instance_pin_xy
from pnr_tool.design.object import DesignObject

GridPos = Tuple[int, int]
Run = Tuple[GridPos, GridPos, bool]  # start, end, is_horizontal

_NEAREST_CHAIN_LIMIT = 64


def _direction_layers(
    design: DesignObject, cfg: Dict[str, Any], plural_key: str, single_key: str, direction: str
) -> List[str]:
    tech_layers = design.tech.get("layers", {})
    named = cfg.get(plural_key)
    if isinstance(named, (list, tuple)) and named:
        chosen = [str(n) for n in named if str(n) in tech_layers]
        if chosen:
            return chosen
    single = cfg.get(single_key)
    from_tech = [
        name
        for name, info in tech_layers.items()
        if info.get("direction") == direction and name != "li1"
    ]
    if single and str(single) in tech_layers:
        ordered = [str(single)] + [n for n in from_tech if n != str(single)]
        return ordered
    return from_tech or [str(cfg.get("default_layer", "met2"))]


class GlobalRouter(RoutingAlgorithm):
    """Global router on a gcell grid with per-layer track capacity.

    1. Capacity: each gcell edge holds ``floor(gcell / layer pitch)`` tracks per
       preferred-direction layer (scaled by ``layer_capacity_scale``), minus the
       tracks that power rings, straps and follow-pin rails cover on that layer.
    2. Pattern pass (L / Z shapes, least overflow), then PathFinder-style
       rip-up and maze reroute of nets on overflowed edges.
    3. Layer assignment per run, then track assignment: every run gets its own
       track inside its gcell, so two nets only overlap when an edge is
       genuinely over capacity.
    """

    def execute(self, design: DesignObject, config: Dict[str, Any]) -> Dict[str, Any]:
        rcfg = config.get("routing", {})
        pitch = float(rcfg.get("grid_pitch_um", 2.0))
        step_budget = int(rcfg.get("step_budget", 50000))
        weight = float(rcfg.get("congestion_weight", 3.0))
        pattern_routing = bool(rcfg.get("pattern_routing", True))
        overflow_passes = max(0, int(rcfg.get("overflow_passes", 3)))
        history_cost = float(rcfg.get("history_cost", 0.5))
        track_assign = bool(rcfg.get("track_assignment", True))
        h_layers = _direction_layers(
            design, rcfg, "horizontal_layers", "horizontal_layer", "horizontal"
        )
        v_layers = _direction_layers(design, rcfg, "vertical_layers", "vertical_layer", "vertical")

        if not design.meta.get("port_positions"):
            assign_port_positions(design)
        port_xy = design.meta.get("port_positions", {})

        minx, miny, maxx, maxy = design.die_area
        gw = max(1, int((maxx - minx) / pitch) + 1)
        gh = max(1, int((maxy - miny) / pitch) + 1)
        gh_edges = max(gh - 1, 1)

        def to_grid(x: float, y: float) -> GridPos:
            gx = int(min(max((x - minx) / pitch, 0), gw - 1))
            gy = int(min(max((y - miny) / pitch, 0), gh - 1))
            return gx, gy

        def to_um(g: GridPos) -> Tuple[float, float]:
            return minx + g[0] * pitch, miny + g[1] * pitch

        n_h = max(gw - 1, 1) * gh
        n_v = gw * gh_edges
        occ_h = [[0] * n_h for _ in h_layers]
        occ_v = [[0] * n_v for _ in v_layers]
        total_h = [0] * n_h
        total_v = [0] * n_v
        hist_h = [0.0] * n_h
        hist_v = [0.0] * n_v

        cap_h_layer, cap_v_layer = _layer_capacities(
            design, rcfg, pitch, gw, gh, gh_edges, h_layers, v_layers,
            avoid_power=bool(rcfg.get("avoid_power", True)),
        )
        cap_h = [sum(c[e] for c in cap_h_layer) for e in range(n_h)]
        cap_v = [sum(c[e] for c in cap_v_layer) for e in range(n_v)]

        routing: Dict[str, Any] = {}
        meta_flags: List[str] = []
        # net -> [(edges, runs-with-layer)] per 2-pin connection, for rip-up and tracks
        net_conns: Dict[str, List[Tuple[List[Tuple[bool, int, int]], List[Tuple[GridPos, GridPos, bool, int]]]]] = {}
        net_terms: Dict[str, List[GridPos]] = {}

        # Prefer short 2-pin nets first (FastRoute-style easy nets before hard).
        ordered_nets: List[Tuple[int, float, str, List[GridPos]]] = []
        for net, ninfo in design.nets.items():
            terminals = self._net_terminals(design, ninfo, port_xy, to_grid)
            if len(terminals) < 2:
                continue
            xs = [t[0] for t in terminals]
            ys = [t[1] for t in terminals]
            span = float((max(xs) - min(xs)) + (max(ys) - min(ys)))
            ordered_nets.append((len(terminals), span, net, terminals))
        ordered_nets.sort(key=lambda item: (item[0], item[1], item[2]))

        grid_args = (gw, gh, gh_edges)

        def route_pair(src: GridPos, dst: GridPos, w: float, use_pattern: bool) -> Tuple[List[GridPos], bool]:
            path: Optional[List[GridPos]] = None
            if use_pattern:
                path = self._pattern_route_fast(
                    src, dst, gw, gh, gh_edges, total_h, total_v, cap_h, cap_v, w
                )
                if path is not None and _path_overflow(path, total_h, total_v, cap_h, cap_v, gh, gh_edges) == 0:
                    return path, False
                pattern_path = path
            else:
                pattern_path = None
            maze = self._route_one(
                src, dst, gw, gh, gh_edges, total_h, total_v, cap_h, cap_v,
                step_budget, w, hist_h, hist_v,
            )
            if maze is not None:
                return maze, False
            # Search budget ran out: keep the least-overflow pattern shape (still
            # congestion-aware) rather than a blind Manhattan line.
            if pattern_path is None:
                pattern_path = self._pattern_route_fast(
                    src, dst, gw, gh, gh_edges, total_h, total_v, cap_h, cap_v, w
                )
            return (pattern_path or self._manhattan(src, dst)), True

        steiner = bool(rcfg.get("steiner_trees", True))
        net_attach: Dict[str, List[Tuple[Optional[GridPos], Optional[GridPos]]]] = {}

        def route_net(net: str, terminals: List[GridPos], w: float, use_pattern: bool) -> bool:
            if not steiner:
                conns = []
                fallback = False
                source = terminals[0]
                for sink in terminals[1:]:
                    path, fb = route_pair(source, sink, w, use_pattern)
                    fallback = fallback or fb
                    conns.append(
                        _commit_path(
                            path, gh, gh_edges, occ_h, occ_v, total_h, total_v,
                            cap_h_layer, cap_v_layer,
                        )
                    )
                    source = sink
                net_conns[net] = conns
                net_attach[net] = [(None, None)] * len(conns)
                return fallback
            conns, attach, fallback = _grow_steiner_tree(
                terminals,
                lambda a, b: route_pair(a, b, w, use_pattern),
                lambda piece: _commit_path(
                    piece, gh, gh_edges, occ_h, occ_v, total_h, total_v,
                    cap_h_layer, cap_v_layer,
                ),
                gh,
                gh_edges,
            )
            net_conns[net] = conns
            net_attach[net] = attach
            return fallback

        # --- Pass 1: pattern routing (L / Z), maze where the pattern overflows ---
        for _npins, _span, net, terminals in ordered_nets:
            net_terms[net] = terminals
            if route_net(net, terminals, weight, pattern_routing):
                meta_flags.append(net)

        # --- Overflow repair: rip-up & maze-reroute congested nets ---
        passes_run = 0
        for _pass in range(overflow_passes):
            overflow_h = {e for e in range(n_h) if total_h[e] > cap_h[e]}
            overflow_v = {e for e in range(n_v) if total_v[e] > cap_v[e]}
            if not overflow_h and not overflow_v:
                break
            passes_run += 1
            if history_cost > 0:
                for e in overflow_h:
                    hist_h[e] += history_cost
                for e in overflow_v:
                    hist_v[e] += history_cost
            victims = []
            for net, conns in net_conns.items():
                n_over = sum(
                    1
                    for edges, _runs in conns
                    for h, eid, _l in edges
                    if (h and eid in overflow_h) or ((not h) and eid in overflow_v)
                )
                if n_over:
                    victims.append((n_over, net))
            victims.sort(key=lambda t: (-t[0], t[1]))
            for _n, net in victims[: max(1, len(victims) // 2 + 1)]:
                for edges, _runs in net_conns[net]:
                    _rip_edges(edges, occ_h, occ_v, total_h, total_v)
                if route_net(net, net_terms[net], weight * 1.5, False) and net not in meta_flags:
                    meta_flags.append(net)

        for net, conns in net_conns.items():
            routing[net] = _runs_to_segments(
                [runs for _e, runs in conns], to_um, h_layers, v_layers
            )
        if track_assign:
            routing = _assign_tracks(
                routing, net_conns, design, to_um, pitch, h_layers, v_layers, minx, miny
            )
        if steiner:
            routing = _join_steiner_pieces(routing, net_attach, h_layers, v_layers, to_um, pitch)
        for segs in routing.values():
            for seg in segs:
                seg.setdefault("role", "global")

        routing = add_pin_stubs(design, routing, config, join_radius_um=2.0 * pitch)
        design.meta["routing_fallbacks"] = meta_flags
        design.meta["routing_overflow_h"] = sum(1 for e in range(n_h) if total_h[e] > cap_h[e])
        design.meta["routing_overflow_v"] = sum(1 for e in range(n_v) if total_v[e] > cap_v[e])
        design.meta["routing_overflow_total"] = int(
            sum(max(0, total_h[e] - cap_h[e]) for e in range(n_h))
            + sum(max(0, total_v[e] - cap_v[e]) for e in range(n_v))
        )
        design.meta["routing_repair_passes"] = passes_run
        # Congestion summary (ratio of demand to capacity on gcell edges)
        util = [total_h[e] / cap_h[e] for e in range(n_h) if cap_h[e] > 0] + [
            total_v[e] / cap_v[e] for e in range(n_v) if cap_v[e] > 0
        ]
        if util:
            nu = len(util)
            design.meta["routing_congestion"] = {
                "edges": nu,
                "max_edge_utilization": round(max(util), 3),
                "mean_edge_utilization": round(sum(util) / nu, 4),
                "edges_over_90pct": round(sum(1 for u in util if u > 0.9) / nu, 5),
                "edges_over_100pct": round(sum(1 for u in util if u > 1.0) / nu, 5),
                "zero_capacity_edges_used": int(
                    sum(1 for e in range(n_h) if cap_h[e] == 0 and total_h[e] > 0)
                    + sum(1 for e in range(n_v) if cap_v[e] == 0 and total_v[e] > 0)
                ),
            }
        design.meta["routing_capacity"] = {
            "h_layers": {name: _median(c) for name, c in zip(h_layers, cap_h_layer)},
            "v_layers": {name: _median(c) for name, c in zip(v_layers, cap_v_layer)},
            "gcell_um": pitch,
        }
        return routing

    @staticmethod
    def _pattern_route(
        src: GridPos,
        dst: GridPos,
        gw: int,
        gh: int,
        gh_edges: int,
        total_h: Sequence[int],
        total_v: Sequence[int],
        cap_h: Sequence[int],
        cap_v: Sequence[int],
        weight: float = 4.0,
    ) -> Optional[List[GridPos]]:
        """Try L-shapes then Z-shapes; keep the one with least overflow, then usage."""
        if src == dst:
            return [src]
        candidates = [
            _l_path(src, dst, bend_h_first=True),
            _l_path(src, dst, bend_h_first=False),
        ]
        mx = (src[0] + dst[0]) // 2
        my = (src[1] + dst[1]) // 2
        candidates.append(_via_point_path(src, (mx, src[1]), (mx, dst[1]), dst))
        candidates.append(_via_point_path(src, (src[0], my), (dst[0], my), dst))
        for off in (1, 2, -1, -2):
            candidates.append(
                _via_point_path(src, (mx + off, src[1]), (mx + off, dst[1]), dst)
            )
            candidates.append(
                _via_point_path(src, (src[0], my + off), (dst[0], my + off), dst)
            )

        best: Optional[List[GridPos]] = None
        best_cost = 1e30
        for path in candidates:
            if not path or any(x < 0 or y < 0 or x >= gw or y >= gh for x, y in path):
                continue
            over = _path_overflow(path, total_h, total_v, cap_h, cap_v, gh, gh_edges)
            cost = weight * over * 10.0 + _path_usage(path, total_h, total_v, gh, gh_edges) * 0.01 + len(path)
            if cost < best_cost:
                best = path
                best_cost = cost
        return best

    @staticmethod
    def _pattern_route_fast(
        src: GridPos,
        dst: GridPos,
        gw: int,
        gh: int,
        gh_edges: int,
        total_h: Sequence[int],
        total_v: Sequence[int],
        cap_h: Sequence[int],
        cap_v: Sequence[int],
        weight: float = 4.0,
    ) -> Optional[List[GridPos]]:
        """Same choice as :meth:`_pattern_route`, without building every
        candidate path: each L/Z shape is scored by walking its straight legs
        (same edges, same order, so the same float sums), and only the winner
        is materialised."""
        if src == dst:
            return [src]
        sx, sy = src
        dx, dy = dst
        mx = (sx + dx) // 2
        my = (sy + dy) // 2
        # (kind, b, c): kind 0/1 = L h-first / v-first; kind 2 = via-point path
        cands: List[Tuple[int, GridPos, GridPos]] = [(0, dst, dst), (1, dst, dst)]
        cands.append((2, (mx, sy), (mx, dy)))
        cands.append((2, (sx, my), (dx, my)))
        for off in (1, 2, -1, -2):
            cands.append((2, (mx + off, sy), (mx + off, dy)))
            cands.append((2, (sx, my + off), (dx, my + off)))
        if sx < 0 or sy < 0 or sx >= gw or sy >= gh:
            return None
        n_th, n_tv = len(total_h), len(total_v)
        best = None
        best_cost = 1e30
        for kind, b, c in cands:
            if kind == 0:
                legs = ((sx, sy, dx, sy), (dx, sy, dx, dy))
            elif kind == 1:
                legs = ((sx, sy, sx, dy), (sx, dy, dx, dy))
            else:
                bx, by = b
                cx, cy = c
                legs = (
                    (sx, sy, bx, sy), (bx, sy, bx, by),  # _l_path(src, b, h-first)
                    (bx, by, bx, cy), (bx, cy, cx, cy),  # _l_path(b, c, v-first)
                    (cx, cy, dx, cy), (dx, cy, dx, dy),  # _l_path(c, dst, h-first)
                )
            ok = True
            for x0, y0, x1, y1 in legs:
                if x1 < 0 or y1 < 0 or x1 >= gw or y1 >= gh:
                    ok = False
                    break
            if not ok:
                continue
            over = 0
            usage = 0.0
            n_pts = 1
            for x0, y0, x1, y1 in legs:
                if x0 != x1:
                    step = 1 if x1 > x0 else -1
                    for x in range(x0, x1, step):
                        n_pts += 1
                        eid = (x if step > 0 else x - 1) * gh + y0
                        t = total_h[eid]
                        if t + 1 > cap_h[eid]:
                            over += 1
                        if 0 <= eid < n_th:
                            usage += float(t)
                elif y0 != y1:
                    step = 1 if y1 > y0 else -1
                    base = x0 * gh_edges
                    for y in range(y0, y1, step):
                        n_pts += 1
                        eid = base + (y if step > 0 else y - 1)
                        t = total_v[eid]
                        if t + 1 > cap_v[eid]:
                            over += 1
                        if 0 <= eid < n_tv:
                            usage += float(t)
            cost = weight * over * 10.0 + usage * 0.01 + n_pts
            if cost < best_cost:
                best = (kind, b, c)
                best_cost = cost
        if best is None:
            return None
        kind, b, c = best
        if kind == 0:
            return _l_path(src, dst, bend_h_first=True)
        if kind == 1:
            return _l_path(src, dst, bend_h_first=False)
        return _via_point_path(src, b, c, dst)

    @staticmethod
    def _net_terminals(
        design: DesignObject,
        ninfo: Dict[str, Any],
        port_xy: Dict[str, Any],
        to_grid: Callable[[float, float], GridPos],
    ) -> List[GridPos]:
        driver = ninfo.get("driver")
        ordered: List[Tuple[str, str]] = list(ninfo.get("pins", []))
        if driver is not None:
            key = tuple(driver)
            ordered.sort(key=lambda p: 0 if tuple(p) == key else 1)

        terminals: List[GridPos] = []
        for inst, pin in ordered:
            xy = instance_pin_xy(design, inst, pin)
            if xy is None:
                if inst.startswith("PORT:"):
                    pos = port_xy.get(inst.split(":", 1)[1])
                    if pos is None:
                        continue
                    xy = (float(pos[0]), float(pos[1]))
                else:
                    placed = design.instances.get(inst)
                    if placed is None:
                        continue
                    xy = (float(placed["x"]), float(placed["y"]))
            terminals.append(to_grid(float(xy[0]), float(xy[1])))
        terminals = list(dict.fromkeys(terminals))
        return GlobalRouter._nearest_chain(terminals)

    @staticmethod
    def _nearest_chain(terminals: List[GridPos]) -> List[GridPos]:
        if len(terminals) < 3 or len(terminals) > _NEAREST_CHAIN_LIMIT:
            return terminals
        remaining = terminals[1:]
        chain = [terminals[0]]
        cur = terminals[0]
        while remaining:
            best_i = min(
                range(len(remaining)),
                key=lambda i: abs(remaining[i][0] - cur[0]) + abs(remaining[i][1] - cur[1]),
            )
            cur = remaining.pop(best_i)
            chain.append(cur)
        return chain

    def _route_one(
        self,
        src: GridPos,
        dst: GridPos,
        gw: int,
        gh: int,
        gh_edges: int,
        total_h: Sequence[int],
        total_v: Sequence[int],
        cap_h: Sequence[int],
        cap_v: Sequence[int],
        budget: int,
        weight: float,
        hist_h: Optional[Sequence[float]] = None,
        hist_v: Optional[Sequence[float]] = None,
    ) -> Optional[List[GridPos]]:
        """A* maze route; edges at or over capacity cost ``weight`` per extra net."""
        if src == dst:
            return [src]
        gx_goal, gy_goal = dst
        pq: List[Tuple[float, float, GridPos]] = [
            (float(abs(src[0] - gx_goal) + abs(src[1] - gy_goal)), 0.0, src)
        ]
        best: Dict[GridPos, float] = {src: 0.0}
        prev: Dict[GridPos, Optional[GridPos]] = {src: None}
        steps = 0
        push = heapq.heappush
        pop = heapq.heappop
        while pq:
            _f, cost, cur = pop(pq)
            if cost > best.get(cur, 1e30):
                continue
            if cur == dst:
                break
            steps += 1
            if steps > budget:
                return None
            x, y = cur
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= gw or ny < 0 or ny >= gh:
                    continue
                if dy == 0:
                    eid = min(x, nx) * gh + y
                    used = total_h[eid]
                    cap = cap_h[eid]
                    hist = float(hist_h[eid]) if hist_h is not None else 0.0
                else:
                    eid = x * gh_edges + min(y, ny)
                    used = total_v[eid]
                    cap = cap_v[eid]
                    hist = float(hist_v[eid]) if hist_v is not None else 0.0
                over = used - cap + 1
                util = used / cap if cap > 0 else 1.0
                ncost = cost + 1.0 + 0.5 * util + hist + (weight * over if over > 0 else 0.0)
                nb = (nx, ny)
                if ncost < best.get(nb, 1e30):
                    best[nb] = ncost
                    prev[nb] = cur
                    push(pq, (ncost + abs(nx - gx_goal) + abs(ny - gy_goal), ncost, nb))
        if dst not in prev:
            return None
        path = [dst]
        while path[-1] != src:
            path.append(prev[path[-1]])  # type: ignore[arg-type]
        path.reverse()
        return path

    @staticmethod
    def _manhattan(src: GridPos, dst: GridPos) -> List[GridPos]:
        path = [src]
        x, y = src
        tx, ty = dst
        while x != tx:
            x += 1 if tx > x else -1
            path.append((x, y))
        while y != ty:
            y += 1 if ty > y else -1
            path.append((x, y))
        return path


def _l_path(src: GridPos, dst: GridPos, bend_h_first: bool) -> List[GridPos]:
    path = [src]
    x, y = src
    tx, ty = dst
    if bend_h_first:
        while x != tx:
            x += 1 if tx > x else -1
            path.append((x, y))
        while y != ty:
            y += 1 if ty > y else -1
            path.append((x, y))
    else:
        while y != ty:
            y += 1 if ty > y else -1
            path.append((x, y))
        while x != tx:
            x += 1 if tx > x else -1
            path.append((x, y))
    return path


def _via_point_path(a: GridPos, b: GridPos, c: GridPos, d: GridPos) -> List[GridPos]:
    path = _l_path(a, b, bend_h_first=True)
    path.extend(_l_path(b, c, bend_h_first=False)[1:])
    path.extend(_l_path(c, d, bend_h_first=True)[1:])
    return path


def _path_usage(
    path: List[GridPos],
    total_h: Optional[Sequence[int]],
    total_v: Optional[Sequence[int]],
    gh: int,
    gh_edges: int,
) -> float:
    """Sum of present occupancy along a pattern. Lower is the preferred L/Z."""
    if total_h is None or total_v is None:
        return 0.0
    cost = 0.0
    for i in range(len(path) - 1):
        x0, y0 = path[i]
        x1, y1 = path[i + 1]
        if y0 == y1:
            eid = min(x0, x1) * gh + y0
            if 0 <= eid < len(total_h):
                cost += float(total_h[eid])
        else:
            eid = x0 * gh_edges + min(y0, y1)
            if 0 <= eid < len(total_v):
                cost += float(total_v[eid])
    return cost


def _path_overflow(
    path: List[GridPos],
    total_h: Sequence[int],
    total_v: Sequence[int],
    cap_h: Sequence[int],
    cap_v: Sequence[int],
    gh: int,
    gh_edges: int,
) -> int:
    """Nets this path would add above capacity (0 = fits everywhere)."""
    over = 0
    for i in range(len(path) - 1):
        x0, y0 = path[i]
        x1, y1 = path[i + 1]
        if y0 == y1:
            eid = min(x0, x1) * gh + y0
            if total_h[eid] + 1 > cap_h[eid]:
                over += 1
        else:
            eid = x0 * gh_edges + min(y0, y1)
            if total_v[eid] + 1 > cap_v[eid]:
                over += 1
    return over


def _median(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[len(ordered) // 2])


def _tracks_in_band(lo: float, hi: float, offset: float, lp: float) -> int:
    """Number of tracks ``offset + k*lp`` with lo <= t < hi."""
    if hi <= lo or lp <= 0:
        return 0
    k0 = math.ceil((lo - offset) / lp - 1e-9)
    k1 = math.ceil((hi - offset) / lp - 1e-9)
    return max(0, k1 - k0)


def _track_coords(lo: float, hi: float, offset: float, lp: float) -> List[float]:
    if hi <= lo or lp <= 0:
        return []
    k0 = math.ceil((lo - offset) / lp - 1e-9)
    out = []
    t = offset + k0 * lp
    while t < hi - 1e-9:
        out.append(t)
        t += lp
    return out


def _layer_geom(design: DesignObject, layer: str) -> Tuple[float, float, float]:
    info = (design.tech.get("layers") or {}).get(layer) or {}
    lp = float(info.get("pitch_um") or 0.46)
    off = float(info.get("offset_um", lp / 2.0))
    sp = float(info.get("min_spacing_um") or 0.14)
    return lp, off, sp


def _layer_capacities(
    design: DesignObject,
    rcfg: Dict[str, Any],
    pitch: float,
    gw: int,
    gh: int,
    gh_edges: int,
    h_layers: List[str],
    v_layers: List[str],
    avoid_power: bool = True,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Tracks per gcell edge per layer, after power-grid blockage."""
    minx, miny, maxx, maxy = (float(v) for v in design.die_area)
    die_w, die_h = maxx - minx, maxy - miny
    scale_cfg = rcfg.get("layer_capacity_scale") or {}
    n_h = max(gw - 1, 1) * gh
    n_v = gw * gh_edges

    def band(g: int, length: float) -> Tuple[float, float]:
        return g * pitch, min((g + 1) * pitch, max(length, pitch))

    cap_h: List[List[int]] = []
    for layer in h_layers:
        lp, off, _sp = _layer_geom(design, layer)
        scale = float(scale_cfg.get(layer, 1.0))
        per_row = [int(_tracks_in_band(*band(gy, die_h), off, lp) * scale) for gy in range(gh)]
        cap = [0] * n_h
        for gx in range(max(gw - 1, 1)):
            base = gx * gh
            for gy in range(gh):
                cap[base + gy] = per_row[gy]
        cap_h.append(cap)
    cap_v: List[List[int]] = []
    for layer in v_layers:
        lp, off, _sp = _layer_geom(design, layer)
        scale = float(scale_cfg.get(layer, 1.0))
        per_col = [int(_tracks_in_band(*band(gx, die_w), off, lp) * scale) for gx in range(gw)]
        cap = [0] * n_v
        for gx in range(gw):
            base = gx * gh_edges
            for gy in range(gh_edges):
                cap[base + gy] = per_col[gx]
        cap_v.append(cap)

    if not avoid_power or not design.power_grid:
        return cap_h, cap_v

    h_idx = {name: i for i, name in enumerate(h_layers)}
    v_idx = {name: i for i, name in enumerate(v_layers)}
    for seg in (design.power_grid or {}).get("segments") or []:
        try:
            x1, y1 = float(seg["x1"]) - minx, float(seg["y1"]) - miny
            x2, y2 = float(seg["x2"]) - minx, float(seg["y2"]) - miny
        except (KeyError, TypeError, ValueError):
            continue
        layer = str(seg.get("layer", ""))
        w = float(seg.get("width_um") or 0.0)
        horizontal = abs(y2 - y1) < 1e-9
        vertical = abs(x2 - x1) < 1e-9
        if not (horizontal or vertical):
            continue
        if horizontal:
            y = y1
            gx_lo = int(min(max(min(x1, x2) / pitch, 0), gw - 1))
            gx_hi = int(min(max(max(x1, x2) / pitch, 0), gw - 1))
            if layer in h_idx:
                lp, off, sp = _layer_geom(design, layer)
                lo, hi = y - w / 2 - sp, y + w / 2 + sp
                for gy in range(max(0, int(lo // pitch)), min(gh - 1, int(hi // pitch)) + 1):
                    blo, bhi = band(gy, die_h)
                    nb = _tracks_in_band(max(lo, blo), min(hi, bhi), off, lp)
                    if nb <= 0:
                        continue
                    cap = cap_h[h_idx[layer]]
                    for gx in range(gx_lo, max(gx_hi, gx_lo + 1)):
                        if gx < gw - 1:
                            e = gx * gh + gy
                            cap[e] = max(0, cap[e] - nb)
            elif layer in v_idx:
                # A horizontal shape on a vertical layer cuts every track it crosses.
                gy_e = int(min(max(y // pitch, 0), gh_edges - 1))
                cap = cap_v[v_idx[layer]]
                for gx in range(gx_lo, gx_hi + 1):
                    cap[gx * gh_edges + gy_e] = 0
        else:
            x = x1
            gy_lo = int(min(max(min(y1, y2) / pitch, 0), gh - 1))
            gy_hi = int(min(max(max(y1, y2) / pitch, 0), gh - 1))
            if layer in v_idx:
                lp, off, sp = _layer_geom(design, layer)
                lo, hi = x - w / 2 - sp, x + w / 2 + sp
                for gx in range(max(0, int(lo // pitch)), min(gw - 1, int(hi // pitch)) + 1):
                    blo, bhi = band(gx, die_w)
                    nb = _tracks_in_band(max(lo, blo), min(hi, bhi), off, lp)
                    if nb <= 0:
                        continue
                    cap = cap_v[v_idx[layer]]
                    for gy in range(gy_lo, max(gy_hi, gy_lo + 1)):
                        if gy < gh_edges:
                            e = gx * gh_edges + gy
                            cap[e] = max(0, cap[e] - nb)
            elif layer in h_idx:
                gx_e = int(min(max(x // pitch, 0), max(gw - 2, 0)))
                cap = cap_h[h_idx[layer]]
                for gy in range(gy_lo, gy_hi + 1):
                    cap[gx_e * gh + gy] = 0
    return cap_h, cap_v


def _path_runs(path: List[GridPos]) -> List[Run]:
    if len(path) < 2:
        return []
    runs: List[Run] = []
    start = path[0]
    prev = path[0]
    direction: Optional[Tuple[int, int]] = None
    for cur in path[1:]:
        d = (cur[0] - prev[0], cur[1] - prev[1])
        if direction is None:
            direction = d
        elif d != direction:
            runs.append((start, prev, direction[1] == 0))
            start = prev
            direction = d
        prev = cur
    if direction is not None:
        runs.append((start, prev, direction[1] == 0))
    return runs


def _run_edges(start: GridPos, end: GridPos, horizontal: bool, gh: int, gh_edges: int) -> List[int]:
    if horizontal:
        y = start[1]
        lo, hi = min(start[0], end[0]), max(start[0], end[0])
        return [x * gh + y for x in range(lo, hi)]
    x = start[0]
    lo, hi = min(start[1], end[1]), max(start[1], end[1])
    return [x * gh_edges + y for y in range(lo, hi)]


def _commit_path(
    path: List[GridPos],
    gh: int,
    gh_edges: int,
    occ_h: List[List[int]],
    occ_v: List[List[int]],
    total_h: List[int],
    total_v: List[int],
    cap_h_layer: List[List[int]],
    cap_v_layer: List[List[int]],
) -> Tuple[List[Tuple[bool, int, int]], List[Tuple[GridPos, GridPos, bool, int]]]:
    """Add ``path`` to occupancy. Returns (edges as (horizontal, eid, layer), runs)."""
    edges_out: List[Tuple[bool, int, int]] = []
    runs_out: List[Tuple[GridPos, GridPos, bool, int]] = []
    for start, end, horizontal in _path_runs(path):
        per_layer = occ_h if horizontal else occ_v
        caps = cap_h_layer if horizontal else cap_v_layer
        totals = total_h if horizontal else total_v
        edges = _run_edges(start, end, horizontal, gh, gh_edges)
        layer_idx = _pick_layer(edges, per_layer, caps)
        for e in edges:
            per_layer[layer_idx][e] += 1
            totals[e] += 1
            edges_out.append((horizontal, e, layer_idx))
        runs_out.append((start, end, horizontal, layer_idx))
    return edges_out, runs_out


def _rip_edges(
    edges: List[Tuple[bool, int, int]],
    occ_h: List[List[int]],
    occ_v: List[List[int]],
    total_h: List[int],
    total_v: List[int],
) -> None:
    """Remove a committed path, from the layer it was actually assigned to."""
    for horizontal, eid, layer_idx in edges:
        per_layer = occ_h if horizontal else occ_v
        totals = total_h if horizontal else total_v
        if per_layer[layer_idx][eid] > 0:
            per_layer[layer_idx][eid] -= 1
        if totals[eid] > 0:
            totals[eid] -= 1


def _pick_layer(
    edges: List[int], per_layer: List[List[int]], caps: List[List[int]]
) -> int:
    """Layer whose worst edge along the run has the most free tracks (lowest first on ties)."""
    best_idx = 0
    best_key: Optional[Tuple[int, int]] = None
    for idx, occ in enumerate(per_layer):
        cap = caps[idx]
        worst_free = min((cap[e] - occ[e] for e in edges), default=0)
        key = (-worst_free, idx)
        if best_key is None or key < best_key:
            best_key = key
            best_idx = idx
    return best_idx


def _runs_to_segments(
    conns: List[List[Tuple[GridPos, GridPos, bool, int]]],
    to_um: Callable[[GridPos], Tuple[float, float]],
    h_layers: List[str],
    v_layers: List[str],
) -> List[dict]:
    segs: List[dict] = []
    for ci, runs in enumerate(conns):
        for start, end, horizontal, layer_idx in runs:
            x1, y1 = to_um(start)
            x2, y2 = to_um(end)
            layer = (h_layers if horizontal else v_layers)[layer_idx]
            segs.append(
                {"layer": layer, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "role": "global", "conn": ci}
            )
    return segs


def _assign_tracks(
    routing: Dict[str, List[dict]],
    net_conns: Dict[str, Any],
    design: DesignObject,
    to_um: Callable[[GridPos], Tuple[float, float]],
    pitch: float,
    h_layers: List[str],
    v_layers: List[str],
    minx: float,
    miny: float,
) -> Dict[str, List[dict]]:
    """Give every global run its own routing track inside its gcell.

    Runs that share a layer and a gcell row (horizontal) or column (vertical)
    are interval-coloured onto the tracks in that band. Only when more runs
    overlap than there are tracks do two nets end up on the same track; that is
    real overflow and DRC reports it as a short. Bends meet exactly at the
    crossing of the two runs' tracks.
    """
    maxx, maxy = float(design.die_area[2]), float(design.die_area[3])
    reserved = _pin_reservations(design)
    # (net, conn index, run index) -> track coordinate
    coord: Dict[Tuple[str, int, int], float] = {}
    groups: Dict[Tuple[bool, int, int], List[Tuple[int, int, str, int, int]]] = {}
    for net, conns in net_conns.items():
        for ci, (_edges, runs) in enumerate(conns):
            for ri, (start, end, horizontal, layer_idx) in enumerate(runs):
                if horizontal:
                    line, lo, hi = start[1], min(start[0], end[0]), max(start[0], end[0])
                else:
                    line, lo, hi = start[0], min(start[1], end[1]), max(start[1], end[1])
                groups.setdefault((horizontal, layer_idx, line), []).append((lo, hi, net, ci, ri))

    for (horizontal, layer_idx, line), items in groups.items():
        layer = (h_layers if horizontal else v_layers)[layer_idx]
        lp, off, _sp = _layer_geom(design, layer)
        origin = miny if horizontal else minx
        limit = (maxy if horizontal else maxx) - origin
        band_lo = line * pitch
        band_hi = min((line + 1) * pitch, max(limit, band_lo + lp))
        tracks = _track_coords(band_lo, band_hi, off, lp) or [band_lo]
        items.sort(key=lambda t: (t[0], t[1], t[2]))
        busy_until = [-1] * len(tracks)  # last gcell index occupied on each track
        owner = [""] * len(tracks)
        spill = 0
        res = reserved.get(layer) if horizontal else None
        for lo, hi, net, ci, ri in items:
            chosen = -1
            fallback = -1
            for t in range(len(tracks)):
                if busy_until[t] < lo or owner[t] == net:
                    if res and _blocked(res, round(origin + tracks[t], 4), minx + lo * pitch, minx + (hi + 1) * pitch, net):
                        if fallback < 0:
                            fallback = t
                        continue
                    chosen = t
                    break
            if chosen < 0:
                chosen = fallback
            if chosen < 0:
                chosen = spill % len(tracks)  # over capacity: shares a track
                spill += 1
            busy_until[chosen] = max(busy_until[chosen], hi)
            owner[chosen] = net
            coord[(net, ci, ri)] = origin + tracks[chosen]

    out: Dict[str, List[dict]] = {}
    for net, conns in net_conns.items():
        segs: List[dict] = []
        for ci, (_edges, runs) in enumerate(conns):
            for ri, (start, end, horizontal, layer_idx) in enumerate(runs):
                c = coord[(net, ci, ri)]
                s_um = to_um(start)
                e_um = to_um(end)
                if horizontal:
                    xa = coord[(net, ci, ri - 1)] if ri > 0 else s_um[0]
                    xb = coord[(net, ci, ri + 1)] if ri + 1 < len(runs) else e_um[0]
                    seg = {"x1": xa, "y1": c, "x2": xb, "y2": c}
                else:
                    ya = coord[(net, ci, ri - 1)] if ri > 0 else s_um[1]
                    yb = coord[(net, ci, ri + 1)] if ri + 1 < len(runs) else e_um[1]
                    seg = {"x1": c, "y1": ya, "x2": c, "y2": yb}
                seg["layer"] = (h_layers if horizontal else v_layers)[layer_idx]
                seg["role"] = "global"
                seg["conn"] = ci
                segs.append(seg)
        out[net] = segs
    for net, segs in routing.items():
        out.setdefault(net, segs)
    return out


def _path_edge_keys(path: List[GridPos], gh: int, gh_edges: int) -> List[Tuple[bool, int]]:
    keys: List[Tuple[bool, int]] = []
    for a, b in zip(path, path[1:]):
        if a[1] == b[1]:
            keys.append((True, min(a[0], b[0]) * gh + a[1]))
        else:
            keys.append((False, a[0] * gh_edges + min(a[1], b[1])))
    return keys


_PRIM_FULL_LIMIT = 300


def _grow_steiner_tree(
    terminals: List[GridPos],
    route_pair: Callable[[GridPos, GridPos], Tuple[List[GridPos], bool]],
    commit: Callable[[List[GridPos]], Any],
    gh: int,
    gh_edges: int,
) -> Tuple[List[Any], List[Tuple[bool, bool]], bool]:
    """Route a multi-pin net as a growing rectilinear Steiner tree.

    Terminals join in Prim order: the next terminal is the one closest to any
    gcell already on the tree (pins *and* wire), and it is routed from that
    nearest tree gcell, so branches tap existing wire and Steiner points fall
    out naturally. Edges the net already owns are never committed twice.

    Returns (committed pieces, per-piece (start_attach, end_attach), fallback).
    An attach flag is set when that end of the piece taps the tree at a gcell
    that is not a terminal (a Steiner point), so it needs a connector later.
    """
    term_set = set(terminals)
    root = terminals[0]
    tree: Set[GridPos] = {root}
    own: Set[Tuple[bool, int]] = set()
    remaining = [t for t in dict.fromkeys(terminals[1:]) if t != root]
    best: Dict[GridPos, Tuple[int, GridPos]] = {
        t: (abs(t[0] - root[0]) + abs(t[1] - root[1]), root) for t in remaining
    }
    full = len(remaining) <= _PRIM_FULL_LIMIT
    pieces: List[Any] = []
    attach: List[Tuple[Optional[GridPos], Optional[GridPos]]] = []
    fallback = False
    while remaining:
        idx = min(range(len(remaining)), key=lambda i: (best[remaining[i]][0], remaining[i]))
        t = remaining.pop(idx)
        if t in tree:
            continue
        src = best[t][1]
        path, fb = route_pair(src, t)
        fallback = fallback or fb
        if not path or path[-1] != t:
            path = (path or [src]) + [t] if (path and path[-1] != t) else [src, t]
        # start from the last gcell that is already on the tree
        k = max(i for i, p in enumerate(path) if p in tree or i == 0)
        path = path[k:]
        keys = _path_edge_keys(path, gh, gh_edges)
        # split into maximal runs of edges the net does not own yet
        cur: List[GridPos] = []
        segs: List[List[GridPos]] = []
        for i, key in enumerate(keys):
            if key in own:
                if len(cur) >= 2:
                    segs.append(cur)
                cur = []
                continue
            if not cur:
                cur = [path[i]]
            cur.append(path[i + 1])
            own.add(key)
        if len(cur) >= 2:
            segs.append(cur)
        for piece in segs:
            s_att = piece[0] if (piece[0] in tree and piece[0] not in term_set) else None
            e_att = piece[-1] if (piece[-1] in tree and piece[-1] not in term_set and piece[-1] != t) else None
            pieces.append(commit(piece))
            attach.append((s_att, e_att))
        new_nodes = [p for p in path if p not in tree]
        tree.update(path)
        if not full:
            new_nodes = [t]
        for r in remaining:
            d0 = best[r][0]
            for p in new_nodes:
                d = abs(r[0] - p[0]) + abs(r[1] - p[1])
                if d < d0:
                    d0 = d
                    best[r] = (d, p)
    return pieces, attach, fallback


def _seg_dir(seg: dict) -> Optional[bool]:
    """True = horizontal, False = vertical, None = zero-length."""
    if abs(float(seg["y1"]) - float(seg["y2"])) < 1e-9 and abs(float(seg["x1"]) - float(seg["x2"])) > 1e-9:
        return True
    if abs(float(seg["x1"]) - float(seg["x2"])) < 1e-9 and abs(float(seg["y1"]) - float(seg["y2"])) > 1e-9:
        return False
    return None


def _project(px: float, py: float, seg: dict) -> Tuple[float, float, float]:
    x1, y1, x2, y2 = float(seg["x1"]), float(seg["y1"]), float(seg["x2"]), float(seg["y2"])
    qx = min(max(px, min(x1, x2)), max(x1, x2))
    qy = min(max(py, min(y1, y2)), max(y1, y2))
    return qx, qy, abs(px - qx) + abs(py - qy)


def _join_steiner_pieces(
    routing: Dict[str, List[dict]],
    net_attach: Dict[str, List[Tuple[Optional[GridPos], Optional[GridPos]]]],
    h_layers: List[str],
    v_layers: List[str],
    to_um: Callable[[GridPos], Tuple[float, float]],
    pitch: float,
) -> Dict[str, List[dict]]:
    """Connect each branch that taps a Steiner point to the wire it taps.

    After track assignment a branch starts on its own track, a little off the
    trunk it grew from. Add a short jog from the branch end to the nearest
    point of an earlier piece, and split that trunk segment at the tap so the
    layer change gets a real via.
    """
    out: Dict[str, List[dict]] = {}
    for net, segs in routing.items():
        flags = net_attach.get(net)
        if not flags or not any(a is not None or b is not None for a, b in flags):
            out[net] = segs
            continue
        by_conn: Dict[int, List[int]] = {}
        for i, sg in enumerate(segs):
            if "conn" in sg:
                by_conn.setdefault(int(sg["conn"]), []).append(i)
        segs = [dict(sg) for sg in segs]
        extra: List[dict] = []
        for ci, (s_att, e_att) in enumerate(flags):
            idxs = by_conn.get(ci)
            if not idxs:
                continue
            ends = []
            if s_att is not None:
                f = segs[idxs[0]]
                ends.append((float(f["x1"]), float(f["y1"]), f, s_att))
            if e_att is not None:
                l = segs[idxs[-1]]
                ends.append((float(l["x2"]), float(l["y2"]), l, e_att))
            for px, py, own_seg, gpos in ends:
                bx0, by0 = to_um(gpos)
                box = (bx0 - 1e-6, by0 - 1e-6, bx0 + pitch + 1e-6, by0 + pitch + 1e-6)
                best_j = -1
                best = (0.0, 0.0, 1e30)
                best_key = (True, True, 1e30)
                # Prefer a tap that lands inside the trunk (no extension along the
                # trunk's track, which could run into another net on that track).
                pool = [(j, sg) for j, sg in enumerate(segs)] + [(-2 - j, sg) for j, sg in enumerate(extra)]
                for j, sg in pool:
                    c = sg.get("conn")
                    if c is None or int(c) >= ci:
                        continue
                    q = _project(px, py, sg)
                    tdir_c = _seg_dir(sg)
                    clamped = (abs(q[0] - px) > 1e-9) if tdir_c is True else (abs(q[1] - py) > 1e-9)
                    inside = box[0] <= q[0] <= box[2] and box[1] <= q[1] <= box[3]
                    key = (not inside, clamped, q[2])
                    if key < best_key:
                        best_key, best, best_j = key, q, j
                if best_j == -1 or best[2] < 1e-9:
                    continue
                qx, qy, _d = best
                tgt = segs[best_j] if best_j >= 0 else extra[-2 - best_j]
                tdir = _seg_dir(tgt)
                odir = _seg_dir(own_seg)
                # leg 1: perpendicular to the trunk, lands on the trunk's line
                if tdir is True:
                    mid = (px, qy)
                    perp_layer = own_seg["layer"] if odir is False else v_layers[0]
                else:
                    mid = (qx, py)
                    perp_layer = own_seg["layer"] if odir is True else h_layers[0]
                if abs(mid[0] - px) + abs(mid[1] - py) > 1e-9:
                    extra.append({"layer": perp_layer, "x1": px, "y1": py, "x2": mid[0], "y2": mid[1],
                                  "role": "global", "conn": ci})
                if abs(mid[0] - qx) + abs(mid[1] - qy) > 1e-9:
                    extra.append({"layer": tgt["layer"], "x1": mid[0], "y1": mid[1], "x2": qx, "y2": qy,
                                  "role": "global", "conn": ci})
                # split the trunk at the tap so the via is at a segment end
                tx1, ty1, tx2, ty2 = float(tgt["x1"]), float(tgt["y1"]), float(tgt["x2"]), float(tgt["y2"])
                interior = (abs(qx - tx1) + abs(qy - ty1) > 1e-9) and (abs(qx - tx2) + abs(qy - ty2) > 1e-9)
                if interior:
                    second = dict(tgt)
                    second["x1"], second["y1"] = qx, qy
                    tgt["x2"], tgt["y2"] = qx, qy
                    extra.append(second)
        out[net] = segs + extra
    return out


def _pin_reservations(design: DesignObject) -> Dict[str, Dict[float, List[Tuple[float, float, str]]]]:
    """Met1 track spans over each cell pin, kept free for that pin's access via.

    For every placed cell pin the met1 track nearest its centre is reserved
    over the pin (plus a via pad). Global met1 runs avoid those spans when
    another track is free, so pin access does not land on someone else's wire.
    """
    tech = design.tech or {}
    info = (tech.get("layers") or {}).get("met1") or {}
    p = float(info.get("pitch_um") or 0.34)
    off = float(info.get("offset_um") or p / 2)
    res: Dict[float, List[Tuple[float, float, str]]] = {}
    for net, ninfo in design.nets.items():
        for inst, pin in ninfo.get("pins", []) or []:
            if str(inst).startswith("PORT:"):
                continue
            xy = instance_pin_xy(design, inst, pin)
            if xy is None:
                continue
            k = round((xy[1] - off) / p)
            ty = round(off + k * p, 4)
            res.setdefault(ty, []).append((xy[0] - 0.6, xy[0] + 0.6, net))
    return {"met1": res}


def _blocked(res: Dict[float, List[Tuple[float, float, str]]], coord: float, lo: float, hi: float, net: str) -> bool:
    for a, b, owner in res.get(coord, ()):
        if owner != net and a < hi and lo < b:
            return True
    return False
