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
        max_iter = int(ec.get("max_iterations", 400))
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
        for ninfo in design.nets.values():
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
            n_nets += 1
        mem_a = np.asarray(mem, dtype=np.intp)
        nid_a = np.asarray(nid, dtype=np.intp)
        fx_arr = np.array([p[0] for p in fixed_xy]) if fixed_xy else np.zeros(0)
        fy_arr = np.array([p[1] for p in fixed_xy]) if fixed_xy else np.zeros(0)
        pins_per_cell = np.bincount(mem_a[mem_a < n], minlength=n).astype(float) if n_nets else np.zeros(n)

        # --- bin grid ---------------------------------------------------------
        m = int(ec.get("bins", 0)) or int(2 ** max(4, min(7, math.ceil(math.log2(math.sqrt(n) * 1.0 + 1)))))
        bw, bh = die_w / m, die_h / m
        areas = widths * heights
        util = float(np.sum(areas)) / (die_w * die_h)
        td = float(target_density) if target_density is not None else min(1.0, util + 0.08)
        td = max(td, util)
        dens = _Density(m, minx, miny, die_w, die_h, widths, heights, td)

        # --- initial placement: cluster at centre (ePlace mIP stand-in) --------
        rng = np.random.default_rng(seed)
        cx0 = np.full(n, minx + die_w / 2) + rng.normal(0, die_w * 0.02, n)
        cy0 = np.full(n, miny + die_h / 2) + rng.normal(0, die_h * 0.02, n)
        x = np.concatenate([cx0, cy0])  # cell centres

        def clamp(v: np.ndarray) -> np.ndarray:
            vx = np.clip(v[:n], minx + widths / 2, minx + die_w - widths / 2)
            vy = np.clip(v[n:], miny + heights / 2, miny + die_h - heights / 2)
            return np.concatenate([vx, vy])

        x = clamp(x)

        def wl_grad(v: np.ndarray, gamma: float) -> Tuple[float, np.ndarray]:
            if not n_nets:
                return 0.0, np.zeros(2 * n)
            gx, wx = _wa_grad(np.concatenate([v[:n], fx_arr]), mem_a, nid_a, n_nets, gamma)
            gy, wy = _wa_grad(np.concatenate([v[n:], fy_arr]), mem_a, nid_a, n_nets, gamma)
            return wx + wy, np.concatenate([gx[:n], gy[:n]])

        # initial gamma / lambda (ePlace eq. 38-ish)
        ovf = dens.overflow(x[:n], x[n:])
        gamma = _gamma(ovf, bw)
        _w, gw = wl_grad(x, gamma)
        _e, gd = dens.grad(x[:n], x[n:])
        lam = float(np.sum(np.abs(gw))) / max(float(np.sum(np.abs(gd))), 1e-12)
        lam *= float(ec.get("initial_lambda_scale", 1.0))
        mu_max = float(ec.get("lambda_growth_max", 1.1))

        def precond(lmb: float) -> np.ndarray:
            p = np.maximum(pins_per_cell + lmb * areas, 1.0)
            return np.concatenate([p, p])

        def total_grad(v: np.ndarray, lmb: float, gam: float) -> np.ndarray:
            _a, g1 = wl_grad(v, gam)
            _b, g2 = dens.grad(v[:n], v[n:])
            return (g1 + lmb * g2) / precond(lmb)

        # Nesterov with Lipschitz-estimated step (ePlace Alg. 1)
        u = x.copy()
        v = x.copy()
        a_k = 1.0
        g_v = total_grad(v, lam, gamma)
        step = 0.1 * bw / max(float(np.max(np.abs(g_v))), 1e-12)
        prev_v = v.copy()
        prev_g = g_v.copy()
        iters = 0
        hpwl_prev = None
        for it in range(max_iter):
            iters = it + 1
            u_new = clamp(v - step * g_v)
            a_new = (1 + math.sqrt(4 * a_k * a_k + 1)) / 2
            v = clamp(u_new + (a_k - 1) / a_new * (u_new - u))
            u, a_k = u_new, a_new
            ovf = dens.overflow(u[:n], u[n:])
            gamma = _gamma(ovf, bw)
            # density weight grows faster while wirelength barely changes
            hp = _hpwl(u, n, fx_arr, fy_arr, mem_a, nid_a, n_nets)
            if hpwl_prev is not None and hpwl_prev > 0:
                dh = (hp - hpwl_prev) / hpwl_prev
                mu = mu_max if dh < 0 else max(0.75, mu_max * (1.0 - 50 * dh))
                lam *= min(mu, mu_max)
            hpwl_prev = hp
            g_v = total_grad(v, lam, gamma)
            dv = float(np.linalg.norm(v - prev_v))
            dg = float(np.linalg.norm(g_v - prev_g))
            if dg > 1e-12 and dv > 1e-12:
                step = min(dv / dg, 4.0 * bw / max(float(np.max(np.abs(g_v))), 1e-12))
            prev_v, prev_g = v.copy(), g_v.copy()
            if ovf <= target_overflow and it > 20:
                break
        xs_c, ys_c = u[:n], u[n:]
        design.meta["eplace"] = {
            "iterations": iters,
            "overflow": round(float(dens.overflow(xs_c, ys_c)), 4),
            "bins": m,
            "target_density": round(td, 3),
            "hpwl_um": round(float(_hpwl(u, n, fx_arr, fy_arr, mem_a, nid_a, n_nets)), 1),
        }

        # --- legalize + refine --------------------------------------------------
        site = site_width(design)
        lx, ly, overflow = abacus_legalize(
            xs_c - widths / 2, ys_c - heights / 2, widths, minx, miny, die_w, row_h, rows, site
        )
        moved = 0
        if refine_passes and n_nets:
            lx, moved = _swap_refine(lx, ly, widths, mem_a, nid_a, n_nets, fx_arr, fy_arr, n, refine_passes, row_h, miny)
        design.meta["placement_refine_moves"] = moved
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


# ------------------------------------------------------------------ wirelength


def _gamma(overflow: float, bin_w: float) -> float:
    """WA smoothing length: wide while cells overlap, tight once spread."""
    k = 20.0 / 9.0 * (min(max(overflow, 0.0), 1.0) - 0.1)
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
    coord: np.ndarray, mem: np.ndarray, nid: np.ndarray, n_nets: int, gamma: float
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
    grad = np.bincount(mem, weights=g, minlength=len(coord))
    return grad, float(np.sum(wa_p - wa_m))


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
        return energy, np.concatenate([-q * ex[bx, by], -q * ey[bx, by]])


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
