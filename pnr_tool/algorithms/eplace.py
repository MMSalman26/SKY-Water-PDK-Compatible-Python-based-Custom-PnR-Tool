"""ePlace-style global placement: weighted-average wirelength + electrostatic density.

The placement is treated as a charge distribution (Lu et al., "ePlace",
TODAES 2015; the model RePlAce and OpenROAD's gpl use):

* wirelength is the smooth weighted-average (WA) model, with the smoothing
  length ``gamma`` shrinking as the placement spreads;
* density is the potential energy of the cells in the field their own
  density makes. The potential solves Poisson's equation on the bin grid,
  done spectrally with DCT/DST, so every cell is pushed out of dense regions
  by the whole chip's charge, not just its neighbours;
* Nesterov's method with a Lipschitz step estimate moves the cells, and the
  density penalty grows each step until bin overflow drops below the target.

The result is legalized with Abacus (cells stay where global placement put
them) and polished with in-row swaps that cut HPWL.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import fft as sfft

from pnr_tool.algorithms.abacus import abacus_legalize
from pnr_tool.algorithms.base import PlacementAlgorithm
from pnr_tool.algorithms.floorplan import assign_port_positions, die_is_placeholder, estimate_die_area
from pnr_tool.algorithms.rows import orientation_for_y, site_width
from pnr_tool.design.object import DesignObject


class ElectrostaticPlacement(PlacementAlgorithm):
    """ePlace-lite global placement, Abacus legalization, swap refinement."""

    def execute(self, design: DesignObject, config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        pc = config.get("placement", {}) or {}
        ec = dict(pc.get("eplace") or {})
        row_h = float(pc.get("row_height_um", design.tech.get("site_height_um", 2.72)))
        seed = int(pc.get("seed", 42))
        max_iter = int(ec.get("max_iterations", 1000))
        target_overflow = float(ec.get("target_overflow", 0.08))
        target_density = ec.get("target_density")
        refine_passes = max(0, int(pc.get("refine_passes", 2)))

        cells = list(design.cells.keys())
        n = len(cells)
        if n == 0:
            return {}
        if die_is_placeholder(design.die_area):
            estimate_die_area(design, config)
        if not design.meta.get("port_positions"):
            assign_port_positions(design)
        if (
            str(pc.get("io_placement", "placement")) == "placement"
            and design.ports
            and not design.meta.get("port_sides")
            and not pc.get("_pin_pass")
        ):
            # ioplacer flow: a quick global placement, ports to the boundary
            # next to the cells they connect to, then the real placement.
            import copy

            pre_cfg = copy.deepcopy(config)
            pre_pc = pre_cfg.setdefault("placement", {})
            pre_pc["_pin_pass"] = True
            pre_pc["timing_driven"] = False
            pre_pc["detailed_placement"] = False
            pre_pc["refine_passes"] = 0
            pre_pc.setdefault("eplace", {})["target_overflow"] = max(target_overflow, 0.25)
            pre = self.execute(design, pre_cfg)
            centres = {
                c: (float(v["x"]) + float(v["width"]) / 2, float(v["y"]) + float(v["height"]) / 2)
                for c, v in pre.items()
            }
            assign_port_positions(design, centres)

        lib_cells = design.library.get("cells", {})
        widths = np.array([float(lib_cells.get(design.cells[c]["cell_type"], {}).get("width", 1.38)) for c in cells])
        heights = np.array([float(lib_cells.get(design.cells[c]["cell_type"], {}).get("height", row_h)) for c in cells])
        row_h = max(row_h, float(np.max(heights)))
        minx, miny, maxx, maxy = (float(v) for v in design.die_area)
        die_w = max(maxx - minx, float(np.max(widths)))
        die_h = max(maxy - miny, row_h)
        rows = max(1, int(round(die_h / row_h)))
        die_h = rows * row_h if rows * row_h <= die_h + 1e-6 else die_h

        # --- netlist: movable cell members + fixed port terminals ---------------
        idx = {c: i for i, c in enumerate(cells)}
        port_xy = design.meta.get("port_positions") or {}
        mem: List[int] = []
        nid: List[int] = []
        fixed_xy: List[Tuple[float, float]] = []
        n_nets = 0
        ep_net_names: List[str] = []
        for net_name, ninfo in design.nets.items():
            movable = set()
            fixed = []
            for inst, _pin in ninfo.get("pins", []):
                if str(inst).startswith("PORT:"):
                    pos = port_xy.get(str(inst).split(":", 1)[1])
                    if pos is not None:
                        fixed.append((float(pos[0]), float(pos[1])))
                elif inst in idx:
                    movable.add(idx[inst])
            if len(movable) + len(fixed) < 2 or not movable:
                continue
            if len(movable) + len(fixed) > 400:
                continue  # huge nets (resets, enables) only blur the WA model
            for i in movable:
                mem.append(i)
                nid.append(n_nets)
            for xy in fixed:
                mem.append(n + len(fixed_xy))
                nid.append(n_nets)
                fixed_xy.append(xy)
            ep_net_names.append(net_name)
            n_nets += 1
        mem_a = np.asarray(mem, dtype=np.intp)
        nid_a = np.asarray(nid, dtype=np.intp)
        fx_arr = np.array([p[0] for p in fixed_xy]) if fixed_xy else np.zeros(0)
        fy_arr = np.array([p[1] for p in fixed_xy]) if fixed_xy else np.zeros(0)
        pins_per_cell = np.bincount(mem_a[mem_a < n], minlength=n).astype(float) if n_nets else np.zeros(n)

        # Net weights: external (design.meta["net_weights"], e.g. from a timing
        # optimizer) times our own timing-criticality weights, updated as the
        # placement spreads (RePlAce timing-driven mode).
        ext_w = design.meta.get("net_weights") or {}
        base_w = np.array([float(ext_w.get(nm, 1.0)) for nm in ep_net_names]) if n_nets else np.ones(0)
        net_w = base_w.copy()
        td_on = bool(pc.get("timing_driven", True)) and n_nets > 0
        td_strength = float(pc.get("timing_net_weight", 2.0))
        td_exp = float(pc.get("timing_criticality_exponent", 8.0))
        td_marks = sorted((float(v) for v in (pc.get("timing_update_overflows") or [0.6, 0.4, 0.25, 0.15])), reverse=True)
        timer = None
        ep_to_timer = None
        td_log: List[Dict[str, Any]] = []
        if td_on:
            from pnr_tool.algorithms.timing_weights import PlacementTimer, criticality_weights

            timer = PlacementTimer(design, idx)
            tpos = {nm: k for k, nm in enumerate(timer.net_names)}
            ep_to_timer = np.array([tpos.get(nm, -1) for nm in ep_net_names], dtype=np.intp)
            if not np.any(ep_to_timer >= 0):
                td_on = False

        def update_timing_weights(v: np.ndarray, ovf_now: float) -> None:
            nonlocal net_w
            crit, info = timer.criticality(v[:n], v[n:])
            c = np.where(ep_to_timer >= 0, crit[np.maximum(ep_to_timer, 0)], 0.0)
            w_new = base_w * criticality_weights(c, td_strength, td_exp)
            net_w = np.maximum(net_w, w_new)
            td_log.append({"overflow": round(ovf_now, 3), "dmax_ns": info["dmax_ns"],
                           "critical_nets": int(np.sum(c > 0.9))})

        # --- bin grid ---------------------------------------------------------
        m = int(ec.get("bins", 0)) or int(2 ** max(4, min(7, math.ceil(math.log2(math.sqrt(n) * 1.0 + 1)))))
        bw, bh = die_w / m, die_h / m
        areas = widths * heights
        util = float(np.sum(areas)) / (die_w * die_h)
        td = float(target_density) if target_density is not None else min(1.0, util + 0.08)
        td = max(td, util)
        dens = _Density(m, minx, miny, die_w, die_h, widths, heights, td)

        # Routability-driven mode (RePlAce): once the placement has mostly
        # spread, estimate routing demand with RUDY, inflate cells in bins
        # whose demand exceeds the track supply, and keep spreading.
        rd_on = bool(pc.get("routability_driven", True)) and n_nets > 0
        rd_marks = sorted((float(v) for v in (pc.get("routability_update_overflows") or [0.3, 0.2])), reverse=True)
        rd_target = float(pc.get("routability_target", 1.5))
        rd_max = float(pc.get("routability_max_inflation", 2.5))
        sup_h, sup_v = _track_supply(design, config)
        infl = np.ones(n)
        rd_log: List[Dict[str, Any]] = []

        # --- initial placement: cluster at centre (ePlace mIP stand-in) --------
        rng = np.random.default_rng(seed)
        cx0 = np.full(n, minx + die_w / 2) + rng.normal(0, die_w * 0.02, n)
        cy0 = np.full(n, miny + die_h / 2) + rng.normal(0, die_h * 0.02, n)
        x = np.concatenate([cx0, cy0])  # cell centres
        if bool(ec.get("initial_place", False)) and n_nets:
            # Quadratic (bound-to-bound) initial placement, as RePlAce's mIP:
            # cells start near their wirelength optimum instead of in one blob.
            x[:n] = _b2b_initial(x[:n], fx_arr, mem_a, nid_a, n_nets, n, minx + die_w / 2,
                                 int(ec.get("initial_place_iterations", 6)))
            x[n:] = _b2b_initial(x[n:], fy_arr, mem_a, nid_a, n_nets, n, miny + die_h / 2,
                                 int(ec.get("initial_place_iterations", 6)))

        def clamp(v: np.ndarray) -> np.ndarray:
            vx = np.clip(v[:n], minx + widths / 2, minx + die_w - widths / 2)
            vy = np.clip(v[n:], miny + heights / 2, miny + die_h - heights / 2)
            return np.concatenate([vx, vy])

        x = clamp(x)

        def wl_grad(v: np.ndarray, gamma: float) -> Tuple[float, np.ndarray]:
            if not n_nets:
                return 0.0, np.zeros(2 * n)
            gx, wx = _wa_grad(np.concatenate([v[:n], fx_arr]), mem_a, nid_a, n_nets, gamma, net_w)
            gy, wy = _wa_grad(np.concatenate([v[n:], fy_arr]), mem_a, nid_a, n_nets, gamma, net_w)
            return wx + wy, np.concatenate([gx[:n], gy[:n]])

        # initial gamma / lambda (ePlace eq. 38-ish)
        ovf = dens.overflow(x[:n], x[n:])
        gamma = _gamma(ovf, bw)
        _w, gw = wl_grad(x, gamma)
        _e, gd = dens.grad(x[:n], x[n:])
        lam = float(np.sum(np.abs(gw))) / max(float(np.sum(np.abs(gd))), 1e-12)
        lam *= float(ec.get("initial_lambda_scale", 0.01))
        mu_max = float(ec.get("lambda_growth_max", 1.05))
        mu_min = float(ec.get("lambda_growth_min", 0.95))
        ref_dh = float(ec.get("reference_hpwl_change", 0.01))

        def precond(lmb: float) -> np.ndarray:
            p = np.maximum(pins_per_cell + lmb * areas, 1.0)
            return np.concatenate([p, p])

        def total_grad(v: np.ndarray, lmb: float, gam: float) -> np.ndarray:
            _a, g1 = wl_grad(v, gam)
            _b, g2 = dens.grad(v[:n], v[n:])
            return (g1 + lmb * g2) / precond(lmb)

        # Nesterov with a backtracked Lipschitz step (ePlace Alg. 1 + 2).
        def lipschitz_step(v1: np.ndarray, g1: np.ndarray, v0: np.ndarray, g0: np.ndarray) -> float:
            dv = float(np.sqrt(np.sum((v1 - v0) ** 2)))
            dg = float(np.sqrt(np.sum((g1 - g0) ** 2)))
            if dg <= 1e-12 or dv <= 1e-12:
                return 0.0
            return dv / dg

        u = x.copy()
        v = x.copy()
        a_k = 1.0
        g_v = total_grad(v, lam, gamma)
        step = 0.1 * bw / max(float(np.max(np.abs(g_v))), 1e-12)
        iters = 0
        hpwl_prev = None
        trace = [] if ec.get("trace") else None
        max_backtrack = int(ec.get("max_backtrack", 10))
        best = None  # (overflow, hpwl, u) once spreading is nearly done
        min_ovf = float("inf")
        for it in range(max_iter):
            iters = it + 1
            for _bt in range(max_backtrack):
                u_new = clamp(v - step * g_v)
                a_new = (1 + math.sqrt(4 * a_k * a_k + 1)) / 2
                v_new = clamp(u_new + (a_k - 1) / a_new * (u_new - u))
                g_new = total_grad(v_new, lam, gamma)
                step_new = lipschitz_step(v_new, g_new, v, g_v)
                if step_new <= 0.0 or step_new > 0.95 * step:
                    break
                step = step_new
            u, v, g_v, a_k = u_new, v_new, g_new, a_new
            if step_new > 0.0:
                step = step_new
            ovf = dens.overflow(u[:n], u[n:])
            gamma = _gamma(ovf, bw)
            hp = _hpwl(u, n, fx_arr, fy_arr, mem_a, nid_a, n_nets)
            if hpwl_prev is not None and hpwl_prev > 0:
                # RePlAce/gpl schedule: grow the density weight by mu_max while
                # HPWL falls, and less (never below mu_min) the faster it rises.
                dh = (hp - hpwl_prev) / hpwl_prev
                mu = mu_max if dh < 0 else mu_max * mu_max ** (-dh / ref_dh)
                lam *= min(max(mu, mu_min), mu_max)
            hpwl_prev = hp
            if trace is not None and (it % 10 == 0):
                trace.append((it, round(ovf, 4), round(hp, 1), lam, step))
            if ovf < 0.3 and (best is None or ovf < best[0] - 0.005 or (ovf < best[0] + 0.005 and hp < best[1])):
                best = (ovf, hp, u.copy())
            min_ovf = min(min_ovf, ovf)
            if td_on and td_marks and ovf <= td_marks[0]:
                while td_marks and ovf <= td_marks[0]:
                    td_marks.pop(0)
                update_timing_weights(u, ovf)
                g_v = total_grad(v, lam, gamma)
            if rd_on and rd_marks and ovf <= rd_marks[0]:
                while rd_marks and ovf <= rd_marks[0]:
                    rd_marks.pop(0)
                ratio = _rudy_ratio(u, n, fx_arr, fy_arr, mem_a, nid_a, n_nets, m, minx, miny, die_w, die_h,
                                    sup_h, sup_v, float(pc.get("routability_detour", 1.3)))
                bx = np.clip(((u[:n] - minx) / bw).astype(int), 0, m - 1)
                by = np.clip(((u[n:] - miny) / bh).astype(int), 0, m - 1)
                r_cell = ratio[bx, by]
                grow = np.clip((r_cell / rd_target) ** 2.33, 1.0, rd_max)
                new = np.minimum(infl * grow, rd_max)
                # never use more than half of the whitespace for inflation
                budget = 0.5 * max(td * die_w * die_h - float(np.sum(areas)), 0.0)
                extra = float(np.sum(areas * (new - 1.0)))
                if extra > budget > 0:
                    new = 1.0 + (new - 1.0) * (budget / extra)
                elif budget <= 0:
                    new = infl
                hot = int(np.sum(ratio > rd_target))
                rd_log.append({"overflow": round(ovf, 3), "max_ratio": round(float(ratio.max()), 3),
                               "hot_bins": hot, "inflated_cells": int(np.sum(new > infl + 1e-6))})
                if np.any(new > infl + 1e-6):
                    infl = new
                    dens = _Density(m, minx, miny, die_w, die_h, widths * infl, heights, td)
                    best = None
                    min_ovf = float("inf")
                    a_k = 1.0
                    v = u.copy()
                    g_v = total_grad(v, lam, gamma)
                    continue
            if ovf <= target_overflow and it > 20:
                break
            # Diverging (overflow climbing back well above its minimum): restart
            # momentum, which stops the overshoot ePlace shows at high lambda.
            if ovf > min_ovf + 0.03 and min_ovf < 0.3:
                a_k = 1.0
                v = u.copy()
                g_v = total_grad(v, lam, gamma)
                if ovf > min_ovf + 0.08:
                    break
        if best is not None and dens.overflow(u[:n], u[n:]) > best[0] + 0.005:
            u = best[2]
        xs_c, ys_c = u[:n], u[n:]
        design.meta["eplace"] = {
            "iterations": iters,
            "overflow": round(float(dens.overflow(xs_c, ys_c)), 4),
            "bins": m,
            "target_density": round(td, 3),
            "hpwl_um": round(float(_hpwl(u, n, fx_arr, fy_arr, mem_a, nid_a, n_nets)), 1),
        }
        if rd_on:
            design.meta["eplace"]["routability_updates"] = rd_log
            design.meta["eplace"]["inflated_area_ratio"] = round(float(np.sum(areas * infl) / np.sum(areas)), 4)
        if td_on:
            design.meta["eplace"]["timing_updates"] = td_log
            design.meta["eplace"]["weighted_nets"] = int(np.sum(net_w > base_w * 1.01))
        if trace is not None:
            design.meta["eplace_trace"] = trace

        # --- legalize + refine --------------------------------------------------
        site = site_width(design)
        lx, ly, overflow = abacus_legalize(
            xs_c - widths / 2, ys_c - heights / 2, widths, minx, miny, die_w, row_h, rows, site
        )
        disp = np.abs(lx - (xs_c - widths / 2)) + np.abs(ly - (ys_c - heights / 2))
        design.meta["legalization"] = {
            "mean_disp_um": round(float(np.mean(disp)), 3),
            "max_disp_um": round(float(np.max(disp)), 3),
            "overflow_cells": int(overflow),
        }
        moved = 0
        dp_stats: Dict[str, int] = {}
        if bool(pc.get("detailed_placement", True)) and n_nets:
            from pnr_tool.algorithms.detailed_place import improve_placement

            lx, ly, dp_stats = improve_placement(
                lx, ly, widths, mem_a, nid_a, n_nets, fx_arr, fy_arr, n, minx, miny, die_w,
                row_h, rows, site, net_w=net_w, passes=int(pc.get("detailed_passes", 2)),
            )
        if refine_passes and n_nets:
            lx, moved = _swap_refine(lx, ly, widths, mem_a, nid_a, n_nets, fx_arr, fy_arr, n, refine_passes, row_h, miny)
        design.meta["placement_refine_moves"] = moved
        design.meta["detailed_placement"] = dp_stats
        design.meta["placement_overflow_cells"] = int(overflow)
        design.meta["die_expanded_by_legalizer"] = False
        design.die_area = (minx, miny, minx + die_w, maxy)

        out: Dict[str, Dict[str, Any]] = {}
        for i, c in enumerate(cells):
            out[c] = {
                "x": float(lx[i]),
                "y": float(ly[i]),
                "orientation": orientation_for_y(float(ly[i]), miny, row_h),
                "is_fixed": False,
                "width": float(widths[i]),
                "height": float(heights[i]),
            }
        return out


# ------------------------------------------------------------- initial place


def _b2b_initial(
    c0: np.ndarray, fixed: np.ndarray, mem: np.ndarray, nid: np.ndarray,
    n_nets: int, n: int, centre: float, iterations: int,
) -> np.ndarray:
    """Bound-to-bound quadratic placement along one axis (Spindler, Kraftwerk2).

    Each net connects every pin to the net's two extreme pins with weight
    ``2 / ((p - 1) * distance)``; re-solving with updated weights makes the
    quadratic cost match HPWL. Fixed ports anchor the system; a weak pull to
    the die centre keeps cells with no path to a port well-posed.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import cg

    c = c0.astype(float).copy()
    order = np.argsort(nid, kind="stable")
    mem_s, nid_s = mem[order], nid[order]
    starts = np.flatnonzero(np.r_[True, nid_s[1:] != nid_s[:-1]])
    counts = np.diff(np.r_[starts, len(nid_s)])
    deg = np.repeat(counts, counts).astype(float)
    eps = 1e-2
    anchor = 1e-4
    for _ in range(max(1, iterations)):
        allc = np.concatenate([c, fixed])
        val = allc[mem_s]
        # index (into mem_s) of each net's min and max pin
        imax = starts + np.array([int(np.argmax(val[a:a + k])) for a, k in zip(starts, counts)], dtype=np.intp)
        imin = starts + np.array([int(np.argmin(val[a:a + k])) for a, k in zip(starts, counts)], dtype=np.intp)
        net_of = np.repeat(np.arange(len(starts)), counts)
        rows: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        wts: List[np.ndarray] = []
        pos = np.arange(len(mem_s))
        for ext in (imin, imax):
            e = ext[net_of]
            keep = pos != e
            # min-max pair only once (from the imin side)
            if ext is imax:
                keep &= pos != imin[net_of]
            a = mem_s[pos[keep]]
            b = mem_s[e[keep]]
            w = 2.0 / ((deg[keep] - 1.0) * np.maximum(np.abs(allc[a] - allc[b]), eps))
            rows.append(a)
            cols.append(b)
            wts.append(w)
        a = np.concatenate(rows)
        b = np.concatenate(cols)
        w = np.concatenate(wts)
        a_mov, b_mov = a < n, b < n
        # Laplacian on movable cells; fixed pins go to the right-hand side
        diag = np.bincount(a[a_mov], weights=w[a_mov], minlength=n) + np.bincount(b[b_mov], weights=w[b_mov], minlength=n)
        both = a_mov & b_mov
        off = coo_matrix(
            (np.concatenate([-w[both], -w[both]]), (np.concatenate([a[both], b[both]]), np.concatenate([b[both], a[both]]))),
            shape=(n, n),
        ).tocsr()
        rhs = np.zeros(n)
        af = a_mov & ~b_mov
        rhs += np.bincount(a[af], weights=w[af] * fixed[b[af] - n], minlength=n)
        bf = b_mov & ~a_mov
        rhs += np.bincount(b[bf], weights=w[bf] * fixed[a[bf] - n], minlength=n)
        diag = diag + anchor * max(float(np.mean(diag)), 1e-9)
        rhs += anchor * max(float(np.mean(diag)), 1e-9) * centre
        from scipy.sparse import diags
        mat = off + diags(diag)
        sol, _info = cg(mat, rhs, x0=c, rtol=1e-6, maxiter=200, M=diags(1.0 / diag))
        c = sol
    return c


# ---------------------------------------------------------------- routability


def _track_supply(design: DesignObject, config: Dict[str, Any]) -> Tuple[float, float]:
    """Routing track length per unit area (1/um) in each direction."""
    rc = config.get("routing", {}) or {}
    layers = (design.tech or {}).get("layers") or {}
    scale = rc.get("layer_capacity_scale") or {}
    derate = float((config.get("placement", {}) or {}).get("routability_supply_derate", 0.7))
    # met1 sits on top of the cells' own rails and pins: count a quarter of it
    pin_layer = {"met1": 0.25}

    def supply(names: Any, fallback: List[str]) -> float:
        total = 0.0
        for name in list(names or fallback):
            p = float((layers.get(name) or {}).get("pitch_um") or 0.0)
            if p > 0:
                total += float(scale.get(name, 1.0)) * pin_layer.get(name, 1.0) / p
        return total * derate

    return (supply(rc.get("horizontal_layers"), ["met1", "met3", "met5"]),
            supply(rc.get("vertical_layers"), ["met2", "met4"]))


def _rudy_ratio(
    v: np.ndarray, n: int, fx: np.ndarray, fy: np.ndarray, mem: np.ndarray, nid: np.ndarray,
    n_nets: int, m: int, minx: float, miny: float, w: float, h: float,
    sup_h: float, sup_v: float, detour: float,
) -> np.ndarray:
    """RUDY demand / track supply per bin (max of the two directions).

    Each net's horizontal wire (bbox width) and vertical wire (bbox height) is
    spread evenly over the bins its bounding box covers (Spindler & Johannes,
    DATE'07).
    """
    bw, bh = w / m, h / m
    xs = np.concatenate([v[:n], fx])[mem]
    ys = np.concatenate([v[n:], fy])[mem]
    xmax, xmin = _net_max_min(xs, nid, n_nets)
    ymax, ymin = _net_max_min(ys, nid, n_nets)
    i0 = np.clip(((xmin - minx) / bw).astype(int), 0, m - 1)
    i1 = np.clip(((xmax - minx) / bw).astype(int), 0, m - 1)
    j0 = np.clip(((ymin - miny) / bh).astype(int), 0, m - 1)
    j1 = np.clip(((ymax - miny) / bh).astype(int), 0, m - 1)
    cover = (i1 - i0 + 1) * (j1 - j0 + 1)
    out = np.zeros((m, m))
    for length, sup in ((xmax - xmin, sup_h), (ymax - ymin, sup_v)):
        val = length * detour / cover / (bw * bh) / max(sup, 1e-9)
        diff = np.zeros((m + 1, m + 1))
        np.add.at(diff, (i0, j0), val)
        np.add.at(diff, (i1 + 1, j0), -val)
        np.add.at(diff, (i0, j1 + 1), -val)
        np.add.at(diff, (i1 + 1, j1 + 1), val)
        out = np.maximum(out, np.cumsum(np.cumsum(diff, axis=0), axis=1)[:m, :m])
    return out


# ------------------------------------------------------------------ wirelength


def _gamma(overflow: float, bin_w: float) -> float:
    """WA smoothing length: wide while cells overlap, tight once spread."""
    # RePlAce/gpl: coefficient 0.25 / bin * 10^(1 - 20/9 (ovf - 0.1)), i.e.
    # gamma = 4 bins * 10^(20/9 (ovf - 0.1) - 1): 40 bins at full overlap,
    # 0.4 bins once spread.
    k = 20.0 / 9.0 * (min(max(overflow, 0.1), 1.0) - 0.1) - 1.0
    return 4.0 * bin_w * (10.0 ** k)


_STARTS_CACHE: List[Any] = [None, None]


def _net_max_min(c: np.ndarray, nid: np.ndarray, n_nets: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-net max/min of ``c``. Members are stored net by net, so a segmented
    reduceat replaces the much slower ``np.maximum.at`` (max/min are exact,
    the result is identical)."""
    starts = None
    if _STARTS_CACHE[0] is nid:
        starts = _STARTS_CACHE[1]
    elif len(nid) and n_nets and bool(np.all(nid[1:] >= nid[:-1])) and int(nid[-1]) == n_nets - 1:
        starts = np.flatnonzero(np.r_[True, nid[1:] != nid[:-1]])
        if len(starts) != n_nets:
            starts = None
        _STARTS_CACHE[0], _STARTS_CACHE[1] = nid, starts
    if starts is None:
        cmax = np.full(n_nets, -np.inf)
        cmin = np.full(n_nets, np.inf)
        np.maximum.at(cmax, nid, c)
        np.minimum.at(cmin, nid, c)
        return cmax, cmin
    return np.maximum.reduceat(c, starts), np.minimum.reduceat(c, starts)


def _wa_grad(
    coord: np.ndarray, mem: np.ndarray, nid: np.ndarray, n_nets: int, gamma: float,
    weights: "np.ndarray | None" = None,
) -> Tuple[np.ndarray, float]:
    """Weighted-average wirelength along one axis and its gradient."""
    c = coord[mem]
    cmax, cmin = _net_max_min(c, nid, n_nets)
    a = np.exp((c - cmax[nid]) / gamma)
    b = np.exp((cmin[nid] - c) / gamma)
    sa = np.bincount(nid, weights=a, minlength=n_nets)
    sb = np.bincount(nid, weights=b, minlength=n_nets)
    ta = np.bincount(nid, weights=c * a, minlength=n_nets)
    tb = np.bincount(nid, weights=c * b, minlength=n_nets)
    wa_p = ta / sa
    wa_m = tb / sb
    g = a / sa[nid] * (1.0 + (c - wa_p[nid]) / gamma) - b / sb[nid] * (1.0 - (c - wa_m[nid]) / gamma)
    if weights is not None:
        g = g * weights[nid]
        wl = float(np.sum(weights * (wa_p - wa_m)))
    else:
        wl = float(np.sum(wa_p - wa_m))
    grad = np.bincount(mem, weights=g, minlength=len(coord))
    return grad, wl


def _hpwl(v: np.ndarray, n: int, fx: np.ndarray, fy: np.ndarray, mem: np.ndarray, nid: np.ndarray, n_nets: int) -> float:
    if not n_nets:
        return 0.0
    total = 0.0
    for coord in (np.concatenate([v[:n], fx]), np.concatenate([v[n:], fy])):
        c = coord[mem]
        cmax, cmin = _net_max_min(c, nid, n_nets)
        total += float(np.sum(cmax - cmin))
    return total


# --------------------------------------------------------------------- density


class _Density:
    """Bin density, Poisson potential and field via DCT (ePlace section 4)."""

    def __init__(self, m: int, minx: float, miny: float, w: float, h: float,
                 widths: np.ndarray, heights: np.ndarray, target: float) -> None:
        self.m = m
        self.minx, self.miny = minx, miny
        self.bw, self.bh = w / m, h / m
        # cells smaller than a bin are smeared over one bin (local smoothing),
        # keeping their charge (area) the same
        self.ew = np.maximum(widths, self.bw)
        self.eh = np.maximum(heights, self.bh)
        self.scale = (widths * heights) / (self.ew * self.eh)
        self.area = widths * heights
        self.target = target
        self.bin_area = self.bw * self.bh
        u = np.arange(m)
        wu = np.pi * u / m
        self.wu = wu[:, None] / self.bw
        self.wv = wu[None, :] / self.bh
        den = self.wu ** 2 + self.wv ** 2
        den[0, 0] = 1.0
        self.inv = 1.0 / den
        self.inv[0, 0] = 0.0

    def _map(self, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
        m = self.m
        x0 = (cx - self.ew / 2 - self.minx) / self.bw
        x1 = (cx + self.ew / 2 - self.minx) / self.bw
        y0 = (cy - self.eh / 2 - self.miny) / self.bh
        y1 = (cy + self.eh / 2 - self.miny) / self.bh
        ix0 = np.clip(np.floor(x0).astype(int), 0, m - 1)
        iy0 = np.clip(np.floor(y0).astype(int), 0, m - 1)
        span_x = int(np.max(np.ceil(x1) - np.floor(x0))) + 1
        span_y = int(np.max(np.ceil(y1) - np.floor(y0))) + 1
        # Collect every (bin, charge) contribution in the order the original
        # nested np.add.at loop applied them, then accumulate with a single
        # bincount: same additions in the same order per bin, bit-identical.
        flat: List[np.ndarray] = []
        wts: List[np.ndarray] = []
        for dx in range(span_x):
            bx = ix0 + dx
            ox = np.clip(np.minimum(x1, bx + 1) - np.maximum(x0, bx), 0, None)
            okx = (bx < m) & (ox > 0)
            for dy in range(span_y):
                by = iy0 + dy
                oy = np.clip(np.minimum(y1, by + 1) - np.maximum(y0, by), 0, None)
                ok = okx & (by < m) & (oy > 0)
                if not np.any(ok):
                    continue
                flat.append(bx[ok] * m + by[ok])
                wts.append(ox[ok] * oy[ok] * self.bin_area * self.scale[ok])
        if not flat:
            return np.zeros((m, m))
        rho = np.bincount(np.concatenate(flat), weights=np.concatenate(wts), minlength=m * m)
        return rho.reshape(m, m)

    def overflow(self, cx: np.ndarray, cy: np.ndarray) -> float:
        rho = self._map(cx, cy)
        over = np.maximum(rho - self.target * self.bin_area, 0.0)
        return float(np.sum(over) / max(np.sum(self.area), 1e-12))

    def grad(self, cx: np.ndarray, cy: np.ndarray) -> Tuple[float, np.ndarray]:
        """Gradient of the density energy w.r.t. cell centres (= -charge * field)."""
        rho = self._map(cx, cy) / self.bin_area
        a = sfft.dctn(rho, type=2, norm="ortho")
        # field components: E = -grad(psi); psi_uv = a_uv / (wu^2 + wv^2)
        ex_c = a * self.wu * self.inv
        ey_c = a * self.wv * self.inv
        # x: sine series in x (DST), cosine in y
        ex = _idst_x_idct_y(ex_c)
        ey = _idst_x_idct_y(ey_c.T).T
        psi = sfft.idctn(a * self.inv, type=2, norm="ortho")
        bx = np.clip(((cx - self.minx) / self.bw).astype(int), 0, self.m - 1)
        by = np.clip(((cy - self.miny) / self.bh).astype(int), 0, self.m - 1)
        q = self.area
        energy = float(np.sum(q * psi[bx, by]))
        # Field sampled bilinearly between bin centres: cells sharing a bin
        # feel different forces, so they separate instead of moving as a block.
        fx = np.clip((cx - self.minx) / self.bw - 0.5, 0.0, self.m - 1.0)
        fy = np.clip((cy - self.miny) / self.bh - 0.5, 0.0, self.m - 1.0)
        i0 = np.minimum(fx.astype(int), self.m - 2) if self.m > 1 else np.zeros(len(fx), int)
        j0 = np.minimum(fy.astype(int), self.m - 2) if self.m > 1 else np.zeros(len(fy), int)
        i1 = np.minimum(i0 + 1, self.m - 1)
        j1 = np.minimum(j0 + 1, self.m - 1)
        tx = fx - i0
        ty = fy - j0

        def interp(f: np.ndarray) -> np.ndarray:
            return ((1 - tx) * (1 - ty) * f[i0, j0] + tx * (1 - ty) * f[i1, j0]
                    + (1 - tx) * ty * f[i0, j1] + tx * ty * f[i1, j1])

        return energy, np.concatenate([-q * interp(ex), -q * interp(ey)])


def _idst_x_idct_y(c: np.ndarray) -> np.ndarray:
    """Evaluate sum_uv c_uv sin(w_u x) cos(w_v y) at bin centres (orthonormal scaling).

    Implemented with an inverse DST-II over axis 0 after shifting the
    coefficients (sin terms have no u=0 component), then an inverse DCT over
    axis 1.
    """
    m = c.shape[0]
    shifted = np.zeros_like(c)
    shifted[:-1, :] = c[1:, :]
    s = sfft.idst(shifted, type=2, axis=0, norm="ortho")
    return sfft.idct(s, type=2, axis=1, norm="ortho")


# ------------------------------------------------------------------ refinement


def _swap_refine(
    xs: np.ndarray, ys: np.ndarray, widths: np.ndarray,
    mem: np.ndarray, nid: np.ndarray, n_nets: int,
    fx: np.ndarray, fy: np.ndarray, n: int, passes: int, row_h: float, miny: float,
) -> Tuple[np.ndarray, int]:
    """Swap neighbours in a row when it cuts HPWL, keeping both inside their old span."""
    nets: List[List[int]] = [[] for _ in range(n_nets)]
    touch: List[List[int]] = [[] for _ in range(n)]
    for cell, k in zip(mem.tolist(), nid.tolist()):
        nets[k].append(cell)
        if cell < n:
            touch[cell].append(k)
    allx = np.concatenate([xs + widths / 2, fx])
    ally = np.concatenate([ys, fy])
    # Python-float mirrors: per-net max/min on a handful of pins is far
    # cheaper in plain Python than through numpy, and max/min are exact.
    allx_l = allx.tolist()
    ally_l = ally.tolist()

    def hp(k: int) -> float:
        mm = nets[k]
        px = [allx_l[i] for i in mm]
        py = [ally_l[i] for i in mm]
        return float(max(px) - min(px) + max(py) - min(py))

    rows: Dict[int, List[int]] = {}
    for i in range(n):
        rows.setdefault(int(round((ys[i] - miny) / row_h)), []).append(i)
    moved = 0
    for _ in range(passes):
        any_move = False
        for r, members in rows.items():
            members.sort(key=lambda i: xs[i])
            for k in range(len(members) - 1):
                a, b = members[k], members[k + 1]
                aff = set(touch[a]) | set(touch[b])
                if not aff:
                    continue
                before = sum(hp(t) for t in aff)
                xa, xb = xs[a], xs[b]
                new_b = xa
                new_a = xb + widths[b] - widths[a]
                xs[a], xs[b] = new_a, new_b
                allx_l[a], allx_l[b] = float(new_a + widths[a] / 2), float(new_b + widths[b] / 2)
                after = sum(hp(t) for t in aff)
                if after + 1e-6 < before:
                    members[k], members[k + 1] = b, a
                    moved += 1
                    any_move = True
                else:
                    xs[a], xs[b] = xa, xb
                    allx_l[a], allx_l[b] = float(xa + widths[a] / 2), float(xb + widths[b] / 2)
        if not any_move:
            break
    return xs, moved
