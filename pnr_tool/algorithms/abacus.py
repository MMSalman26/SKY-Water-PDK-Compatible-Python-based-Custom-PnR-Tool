"""Abacus legalization (Spindler et al., ISPD'08) on the sky130 site grid.

Cells are taken in order of global-placement x. Each one is tried in the rows
near its global y; in a row it is appended to the right end and, where it
overlaps the cluster before it, merged into that cluster, which then moves to
the position that minimizes the cluster's total squared displacement
(``x = q / e``), clamped to the row. The row with the lowest displacement
wins. Unlike packing every row edge to edge, cells stay close to where global
placement put them, and whitespace stays where global placement left it.

Positions are computed in whole sites, so every cell lands on the grid.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np


class _Cluster:
    __slots__ = ("x", "e", "q", "w", "cells")

    def __init__(self, x: float, e: float, q: float, w: int, cells: List[int]) -> None:
        self.x = x
        self.e = e
        self.q = q
        self.w = w
        self.cells = cells


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _trial(clusters: List[_Cluster], xi: float, wi: int, cap: int) -> Tuple[float, int, float, float, int]:
    """Where would a cell (target ``xi`` sites, ``wi`` sites wide) end up?

    Returns (cell_x, k, e, q, w): the cell's x, the index of the last cluster
    left untouched, and the merged cluster's e/q/w. Nothing is mutated.
    """
    e, q, w = 1.0, float(xi), wi
    x = _clamp(q / e, 0.0, float(cap - w))
    k = len(clusters) - 1
    while k >= 0 and clusters[k].x + clusters[k].w > x + 1e-9:
        c = clusters[k]
        q = c.q + q - e * c.w
        e = c.e + e
        w = c.w + w
        x = _clamp(q / e, 0.0, float(cap - w))
        k -= 1
    return x + w - wi, k, e, q, w


def abacus_legalize(
    xs: Sequence[float],
    ys: Sequence[float],
    widths: Sequence[float],
    minx: float,
    miny: float,
    die_w: float,
    row_h: float,
    rows: int,
    site: float = 0.46,
    row_search: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Legalize lower-left corners ``xs``/``ys`` into ``rows`` rows of sites.

    Returns (x, y, overflow): overflow counts cells that fit in no row (they
    are put at the right end of the least-full row and will overlap).
    ``row_search`` limits how many rows away from the global y are tried
    (0 = all rows, stopping once the vertical move alone costs more than the
    best row found).
    """
    n = len(xs)
    site = site if site > 0 else 0.46
    cap = int(math.floor(die_w / site + 1e-6))
    w_sites = [max(1, int(math.ceil(float(w) / site - 1e-6))) for w in widths]
    row_clusters: List[List[_Cluster]] = [[] for _ in range(rows)]
    row_used = [0] * rows
    out_x = np.zeros(n)
    out_y = np.zeros(n)
    overflow = 0
    order = sorted(range(n), key=lambda i: (float(xs[i]), i))
    for i in order:
        xi = (float(xs[i]) - minx) / site
        wi = w_sites[i]
        r0 = int(_clamp(round((float(ys[i]) - miny) / row_h), 0, rows - 1))
        best = None
        limit = rows if row_search <= 0 else row_search + 1
        for d in range(limit):
            dy_cost = d * row_h
            if best is not None and dy_cost >= best[0]:
                break
            for r in ((r0,) if d == 0 else (r0 - d, r0 + d)):
                if r < 0 or r >= rows:
                    continue
                if row_used[r] + wi > cap:
                    continue
                cx, k, e, q, w = _trial(row_clusters[r], xi, wi, cap)
                dy = abs(miny + r * row_h - float(ys[i]))
                cost = abs(cx - xi) * site + dy
                if best is None or cost < best[0]:
                    best = (cost, r, k, e, q, w)
        if best is None:
            overflow += 1
            r = int(np.argmin(row_used))
            cx, k, e, q, w = _trial(row_clusters[r], xi, wi, max(cap, row_used[r] + wi))
            best = (0.0, r, k, e, q, w)
        _cost, r, k, e, q, w = best
        clusters = row_clusters[r]
        merged_cells: List[int] = []
        for c in clusters[k + 1 :]:
            merged_cells.extend(c.cells)
        merged_cells.append(i)
        del clusters[k + 1 :]
        x = _clamp(q / e, 0.0, float(max(cap, w) - w))
        clusters.append(_Cluster(x, e, q, w, merged_cells))
        row_used[r] += wi

    # Round clusters onto whole sites without creating overlaps.
    for r, clusters in enumerate(row_clusters):
        y = miny + r * row_h
        cursor = 0
        placed: List[Tuple[int, int]] = []  # (cell, site position)
        for c in clusters:
            pos = max(int(round(c.x)), cursor)
            for cell in c.cells:
                placed.append((cell, pos))
                pos += w_sites[cell]
            cursor = pos
        # anything pushed past the row end slides back left
        end = cap
        for idx in range(len(placed) - 1, -1, -1):
            cell, pos = placed[idx]
            if pos + w_sites[cell] > end:
                pos = max(0, end - w_sites[cell])
            placed[idx] = (cell, pos)
            end = pos
        for cell, pos in placed:
            out_x[cell] = minx + pos * site
            out_y[cell] = y
    return out_x, out_y, overflow
