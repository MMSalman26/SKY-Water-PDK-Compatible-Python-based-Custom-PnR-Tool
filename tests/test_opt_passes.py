"""Bounded placement, routing, DRC, STA, and IR accuracy passes."""

from __future__ import annotations

import math

import numpy as np

from pnr_tool.algorithms.placement import _criticality_weights, _refine_rows
from pnr_tool.algorithms.routing import _path_usage
from pnr_tool.checkers.drc import MetalRect, _coalesce_colinear
from pnr_tool.checkers.ir_drop import _nearest_node_voltages
from pnr_tool.checkers.sta import _combine_slew


def test_long_nets_get_higher_criticality():
    xs = np.array([0.0, 1.0, 0.0, 10.0])
    ys = np.array([0.0, 0.0, 0.0, 0.0])
    member = np.array([0, 1, 2, 3])
    net_id = np.array([0, 0, 1, 1])
    w = _criticality_weights(xs, ys, member, net_id, 2, 0.5)
    assert w[1] > w[0]


def test_row_swap_cuts_hpwl():
    xs = np.array([0.0, 1.0, 2.0])
    ys = np.array([0.0, 0.0, 0.0])
    widths = np.array([1.0, 1.0, 1.0])
    member = np.array([0, 2])
    net_id = np.array([0, 0])
    xs2, _, moved = _refine_rows(
        xs.copy(), ys.copy(), widths, member, net_id, 1,
        0.0, 0.0, 3.0, 2.72, 0.0, 1, 2,
    )
    assert moved >= 1
    assert abs(float(xs2[0]) - float(xs2[2])) < 2.0 - 1e-6


def test_pattern_usage_prefers_empty_track():
    # Horizontal edge at y=0 between x=0 and x=1 uses eid = min(x)*gh + y.
    gh, gh_edges = 2, 1
    busy = _path_usage([(0, 0), (1, 0)], [5, 0], [0, 0], gh, gh_edges)
    quiet = _path_usage([(0, 1), (1, 1)], [5, 0], [0, 0], gh, gh_edges)
    assert busy > quiet


def test_colinear_same_net_merges():
    a = MetalRect("n", "met2", (0.0, 0.0, 4.0, 0.14), 0.14, "wire", True)
    b = MetalRect("n", "met2", (4.0, 0.0, 8.0, 0.14), 0.14, "wire", True)
    c = MetalRect("m", "met2", (0.0, 2.0, 8.0, 2.14), 0.14, "wire", True)
    merged = _coalesce_colinear([a, b, c])
    assert len(merged) == 2
    spans = sorted(r.bbox[2] - r.bbox[0] for r in merged)
    assert spans[1] > 7.5


def test_slew_combines_in_quadrature():
    assert _combine_slew(3.0, 4.0) == 5.0
    assert _combine_slew(3.0, 4.0) < 3.0 + 4.0
    assert math.isclose(_combine_slew(0.0, 0.2), 0.2)


def test_ir_sample_is_idw_not_one_node():
    node_xy = [(0.0, 0.0), (2.0, 0.0)]
    V = np.array([1.0, 3.0])
    got = _nearest_node_voltages(
        np.array([1.0]),
        np.array([0.0]),
        node_xy,
        V,
        [0, 1],
    )
    assert abs(float(got[0]) - 2.0) < 0.05
