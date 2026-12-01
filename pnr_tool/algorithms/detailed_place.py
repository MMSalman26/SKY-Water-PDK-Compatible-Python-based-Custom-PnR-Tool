"""Detailed placement: global moves into whitespace plus local swaps.

After Abacus every cell is legal but only locally optimal. Two classic passes
(FastPlace-DP, OpenDP ``improve_placement``) recover wirelength:

* **Global move**: for each cell compute its *optimal region*, the median box
  of the bounding boxes of its nets with the cell itself removed. If the cell
  sits outside it, look for a free gap wide enough near the region's centre
  (in that row and the rows next to it) and move there when the weighted HPWL
  of the cell's nets drops.
* **Global swap**: if no gap fits, try swapping with a same-width cell near
  the optimal point.

Everything stays on the site grid and inside the rows; no cell overlaps.
"""

from __future__ import annotations

import bisect
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class _Rows:
    """Per-row sorted occupancy (site units) for gap queries."""

    def __init__(self, xs_site: List[int], row_of: List[int], w_sites: List[int], rows: int, cap: int) -> None:
        self.cap = cap
        self.starts: List[List[int]] = [[] for _ in range(rows)]
        self.cells: List[List[int]] = [[] for _ in range(rows)]
        order = sorted(range(len(xs_site)), key=lambda i: (row_of[i], xs_site[i]))
        for i in order:
            r = row_of[i]
            self.starts[r].append(xs_site[i])
            self.cells[r].append(i)
        self.w = w_sites

    def remove(self, r: int, x: int, cell: int) -> None:
        k = bisect.bisect_left(self.starts[r], x)
        while self.cells[r][k] != cell:
            k += 1
        del self.starts[r][k]
        del self.cells[r][k]

    def insert(self, r: int, x: int, cell: int) -> None:
        k = bisect.bisect_left(self.starts[r], x)
        self.starts[r].insert(k, x)
        self.cells[r].insert(k, cell)

    def best_gap(self, r: int, target: int, width: int, window: int) -> Optional[int]:
        """Legal start (sites) for ``width`` closest to ``target`` within +-window."""
        st, cl, w = self.starts[r], self.cells[r], self.w
        nst = len(st)

        def gap(g: int) -> Tuple[int, int]:
            left_end = st[g - 1] + w[cl[g - 1]] if g > 0 else 0
            right_start = st[g] if g < nst else self.cap
            return left_end, right_start

        k = bisect.bisect_right(st, target)
        best: Optional[Tuple[int, int]] = None
        for g in range(k, nst + 1):  # gaps to the right
            lo, hi = gap(g)
            if lo - target > window:
                break
            if hi - lo >= width:
                pos = min(max(target, lo), hi - width)
                best = (abs(pos - target), pos)
                break
        for g in range(k - 1, -1, -1):  # gaps to the left
            lo, hi = gap(g)
            if target - hi > window:
                break
            if hi - lo >= width:
                pos = min(max(target, lo), hi - width)
                d = abs(pos - target)
                if best is None or d < best[0]:
                    best = (d, pos)
                break
        if best is None or best[0] > window:
            return None
        return best[1]


def improve_placement(
    xs: np.ndarray,
    ys: np.ndarray,
    widths: np.ndarray,
    mem: np.ndarray,
    nid: np.ndarray,
    n_nets: int,
    fx: np.ndarray,
    fy: np.ndarray,
    n: int,
    minx: float,
    miny: float,
    die_w: float,
    row_h: float,
    rows: int,
    site: float,
    net_w: Optional[np.ndarray] = None,
    passes: int = 2,
    row_window: int = 1,
    max_net_degree: int = 64,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Return improved lower-left (xs, ys) and move statistics."""
    xs = np.asarray(xs, dtype=float).copy()
    ys = np.asarray(ys, dtype=float).copy()
    if n == 0 or n_nets == 0:
        return xs, ys, {"global_moves": 0, "global_swaps": 0}
    site = site if site > 0 else 0.46
    cap = int(math.floor(die_w / site + 1e-6))
    w_sites = [max(1, int(math.ceil(float(w) / site - 1e-6))) for w in widths]
    xs_site = [int(round((float(x) - minx) / site)) for x in xs]
    row_of = [int(min(max(round((float(y) - miny) / row_h), 0), rows - 1)) for y in ys]
    occ = _Rows(xs_site, row_of, w_sites, rows, cap)

    nets: List[List[int]] = [[] for _ in range(n_nets)]
    touch: List[List[int]] = [[] for _ in range(n)]
    for cell, k in zip(mem.tolist(), nid.tolist()):
        nets[k].append(cell)
        if cell < n:
            touch[cell].append(k)
    wts = (net_w if net_w is not None else np.ones(n_nets)).tolist()
    half_w = [float(w) / 2 for w in widths]
    # pin = cell centre; fixed terminals follow movable cells in the arrays
    px = [float(xs[i]) + half_w[i] for i in range(n)] + [float(v) for v in fx]
    py = [float(ys[i]) + float(row_h) / 2 for i in range(n)] + [float(v) for v in fy]

    def net_cost(k: int) -> float:
        mm = nets[k]
        xx = [px[i] for i in mm]
        yy = [py[i] for i in mm]
        return wts[k] * (max(xx) - min(xx) + max(yy) - min(yy))

    def cells_cost(cells: Sequence[int]) -> float:
        ks = set()
        for c in cells:
            ks.update(touch[c])
        return sum(net_cost(k) for k in ks)

    def optimal_point(i: int) -> Optional[Tuple[float, float, float, float]]:
        lo_x: List[float] = []
        hi_x: List[float] = []
        lo_y: List[float] = []
        hi_y: List[float] = []
        for k in touch[i]:
            mm = nets[k]
            if len(mm) > max_net_degree:
                continue
            xx = [px[j] for j in mm if j != i]
            yy = [py[j] for j in mm if j != i]
            if not xx:
                continue
            lo_x.append(min(xx))
            hi_x.append(max(xx))
            lo_y.append(min(yy))
            hi_y.append(max(yy))
        if not lo_x:
            return None
        bx = sorted(lo_x + hi_x)
        by = sorted(lo_y + hi_y)
        m = len(bx)
        return bx[(m - 1) // 2], bx[m // 2], by[(m - 1) // 2], by[m // 2]

    moves = 0
    swaps = 0
    window = max(8, int(4 * row_h / site))
    order = list(range(n))
    for _p in range(max(1, passes)):
        changed = 0
        # most-connected cells first: they gain the most
        order.sort(key=lambda i: -len(touch[i]))
        for i in order:
            reg = optimal_point(i)
            if reg is None:
                continue
            x_lo, x_hi, y_lo, y_hi = reg
            cxi, cyi = px[i], py[i]
            if x_lo - 1e-9 <= cxi <= x_hi + 1e-9 and y_lo - row_h / 2 <= cyi <= y_hi + row_h / 2:
                continue
            tx = min(max(cxi, x_lo), x_hi)
            ty = min(max(cyi, y_lo), y_hi)
            r_target = int(min(max(round((ty - row_h / 2 - miny) / row_h), 0), rows - 1))
            t_site = int(round((tx - half_w[i] - minx) / site))
            t_site = min(max(t_site, 0), cap - w_sites[i])
            r_old = row_of[i]
            x_old = xs_site[i]
            before = cells_cost([i])
            occ.remove(r_old, x_old, i)
            best: Optional[Tuple[float, int, int]] = None
            for dr in range(-row_window, row_window + 1):
                r = r_target + dr
                if r < 0 or r >= rows:
                    continue
                pos = occ.best_gap(r, t_site, w_sites[i], window)
                if pos is None:
                    continue
                px[i] = minx + pos * site + half_w[i]
                py[i] = miny + r * row_h + row_h / 2
                after = cells_cost([i])
                if after < before - 1e-6 and (best is None or after < best[0]):
                    best = (after, r, pos)
            if best is not None:
                _a, r, pos = best
                occ.insert(r, pos, i)
                xs_site[i], row_of[i] = pos, r
                px[i] = minx + pos * site + half_w[i]
                py[i] = miny + r * row_h + row_h / 2
                moves += 1
                changed += 1
                continue
            # no gap helped: restore, then try a swap with an equal-width cell
            occ.insert(r_old, x_old, i)
            px[i] = minx + x_old * site + half_w[i]
            py[i] = miny + r_old * row_h + row_h / 2
            st = occ.starts[r_target]
            cl = occ.cells[r_target]
            k0 = bisect.bisect_left(st, t_site)
            for k in range(max(0, k0 - 2), min(len(st), k0 + 3)):
                j = cl[k]
                if j == i or w_sites[j] != w_sites[i]:
                    continue
                before2 = cells_cost([i, j])
                xi, ri, xj, rj = xs_site[i], row_of[i], xs_site[j], row_of[j]
                px[i], py[i] = minx + xj * site + half_w[i], miny + rj * row_h + row_h / 2
                px[j], py[j] = minx + xi * site + half_w[j], miny + ri * row_h + row_h / 2
                after2 = cells_cost([i, j])
                if after2 < before2 - 1e-6:
                    occ.remove(ri, xi, i)
                    occ.remove(rj, xj, j)
                    occ.insert(rj, xj, i)
                    occ.insert(ri, xi, j)
                    xs_site[i], row_of[i], xs_site[j], row_of[j] = xj, rj, xi, ri
                    swaps += 1
                    changed += 1
                    break
                px[i], py[i] = minx + xi * site + half_w[i], miny + ri * row_h + row_h / 2
                px[j], py[j] = minx + xj * site + half_w[j], miny + rj * row_h + row_h / 2
        if changed == 0:
            break
    out_x = np.array([minx + xs_site[i] * site for i in range(n)])
    out_y = np.array([miny + row_of[i] * row_h for i in range(n)])
    return out_x, out_y, {"global_moves": moves, "global_swaps": swaps}
