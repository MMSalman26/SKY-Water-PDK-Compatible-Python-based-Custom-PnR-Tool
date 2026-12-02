"""Placement convergence, detailed placement, CTS balancing, floorplan and PDN checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pnr_tool.algorithms.clock_opt import _cluster_nodes
from pnr_tool.algorithms.detailed_place import improve_placement
from pnr_tool.algorithms.eplace import ElectrostaticPlacement, _gamma
from pnr_tool.algorithms.floorplan import assign_port_positions, estimate_die_area
from pnr_tool.algorithms.power_plan import plan_power
from pnr_tool.config import load_config
from pnr_tool.design.graph import infer_drivers
from pnr_tool.design.object import DesignObject
from pnr_tool.io.verilog_parser import elaborate, parse_verilog_file

FIXTURES = Path(__file__).parent / "fixtures"


def _load(library_tech, name: str):
    library, tech = library_tech
    design = elaborate(parse_verilog_file(FIXTURES / name), library_cell_names=set(library["cells"]))
    design.library = library
    design.tech = tech
    infer_drivers(design)
    return design


def test_gamma_matches_replace_schedule():
    # 40 bins at full overlap, 0.4 bins once spread (RePlAce gpl)
    assert _gamma(1.0, 1.0) == pytest.approx(40.0, rel=1e-6)
    assert _gamma(0.1, 1.0) == pytest.approx(0.4, rel=1e-6)
    assert _gamma(0.01, 1.0) == pytest.approx(0.4, rel=1e-6)


def _medium(library_tech):
    path = FIXTURES / "medium_design.v"
    if not path.exists():
        pytest.skip("medium_design.v fixture not generated")
    return _load(library_tech, "medium_design.v")


def test_eplace_converges_and_reports_stats(library_tech):
    design = _medium(library_tech)
    cfg = load_config()
    estimate_die_area(design, cfg)
    design.instances = ElectrostaticPlacement().execute(design, cfg)
    ep = design.meta["eplace"]
    assert ep["overflow"] <= cfg["placement"]["eplace"]["target_overflow"] + 0.02
    assert ep["iterations"] < cfg["placement"]["eplace"]["max_iterations"]
    assert design.meta["legalization"]["max_disp_um"] >= 0.0
    # placement-driven pins: every port got an edge
    assert set(design.meta["port_sides"]) == set(design.ports)


def test_detailed_placement_is_legal_and_never_worse():
    rng = np.random.default_rng(1)
    n, rows, site, row_h = 60, 6, 0.46, 2.72
    widths = rng.choice([0.92, 1.38, 1.84], size=n)
    # cells packed left-to-right row by row, nets join random far pairs
    xs, ys, row, cur = [], [], 0, 0.0
    for w in widths:
        if cur + w > 40.0:
            row, cur = row + 1, 0.0
        xs.append(cur)
        ys.append(row * row_h)
        cur += w
    xs, ys = np.array(xs), np.array(ys)
    rows = int(ys.max() / row_h) + 2
    pairs = [(int(a), int(b)) for a, b in rng.integers(0, n, size=(80, 2)) if a != b]
    mem = np.array([c for p in pairs for c in p], dtype=np.intp)
    nid = np.repeat(np.arange(len(pairs)), 2).astype(np.intp)

    def hpwl(x, y):
        cx, cy = x + widths / 2, y
        return sum(abs(cx[a] - cx[b]) + abs(cy[a] - cy[b]) for a, b in pairs)

    before = hpwl(xs, ys)
    nx, ny, stats = improve_placement(xs, ys, widths, mem, nid, len(pairs), np.zeros(0), np.zeros(0),
                                      n, 0.0, 0.0, 60.0, row_h, rows, site)
    assert hpwl(nx, ny) <= before + 1e-6
    assert stats["global_moves"] + stats["global_swaps"] > 0
    spans = {}
    for i in range(n):
        assert abs(nx[i] / site - round(nx[i] / site)) < 1e-6
        assert 0.0 <= nx[i] and nx[i] + widths[i] <= 60.0 + 1e-6
        spans.setdefault(round(ny[i] / row_h), []).append((nx[i], nx[i] + widths[i]))
    for s in spans.values():
        s.sort()
        for (a0, a1), (b0, b1) in zip(s, s[1:]):
            assert a1 <= b0 + 1e-6


def test_cts_clusters_are_equal_size():
    nodes = [(f"f{i}", "CLK") for i in range(100)]
    rng = np.random.default_rng(3)
    xy = {nd: (float(rng.uniform(0, 300)), float(rng.uniform(0, 100))) for nd in nodes}
    clusters = _cluster_nodes(nodes, xy, 16, 10)
    sizes = sorted(len(c["nodes"]) for c in clusters)
    assert len(clusters) == 7  # ceil(100 / 16)
    assert sizes[-1] - sizes[0] <= 1
    assert sum(sizes) == 100


def test_die_snapped_to_sites_rows_and_aspect(library_tech):
    design = _load(library_tech, "golden_seq.v")
    cfg = load_config()
    cfg["placement"]["aspect_ratio"] = 0.5
    minx, miny, maxx, maxy = estimate_die_area(design, cfg)
    w, h = maxx - minx, maxy - miny
    assert abs(w / 0.46 - round(w / 0.46)) < 1e-6
    assert abs(h / 2.72 - round(h / 2.72)) < 1e-6
    fp = design.meta["floorplan"]
    assert fp["num_rows"] == round(h / 2.72)
    # minimum die holds the rings even for a tiny netlist
    assert w >= 10.0 and h >= 10.0


def test_power_rings_never_cross_other_net_on_same_layer(library_tech):
    design = DesignObject(name="pdn", die_area=(0.0, 0.0, 120.06, 119.68))
    design.library, design.tech = library_tech
    grid = plan_power(design, load_config())
    segs = [s for s in grid["segments"] if s["role"] in ("ring", "strap")]

    def rect(s):
        hw = s["width_um"] / 2
        return (min(s["x1"], s["x2"]) - hw, min(s["y1"], s["y2"]) - hw,
                max(s["x1"], s["x2"]) + hw, max(s["y1"], s["y2"]) + hw)

    for i, a in enumerate(segs):
        ra = rect(a)
        for b in segs[i + 1:]:
            if a["layer"] != b["layer"] or a["net"] == b["net"]:
                continue
            rb = rect(b)
            overlap = ra[0] < rb[2] and rb[0] < ra[2] and ra[1] < rb[3] and rb[1] < ra[3]
            assert not overlap, (a, b)


def test_clock_port_starts_mid_left_edge():
    design = DesignObject(name="p", die_area=(0.0, 0.0, 40.0, 20.0))
    design.ports = {"clk": {"direction": "input"}, "a": {"direction": "input"}, "y": {"direction": "output"}}
    pos = assign_port_positions(design)
    x, y = pos["clk"]
    assert x == 0.0 and 8.0 <= y <= 12.0


def test_rudy_ratio_peaks_where_nets_overlap():
    from pnr_tool.algorithms.eplace import _rudy_ratio

    # 4 cells, two nets crossing the left half, nothing on the right
    xs = np.array([1.0, 9.0, 1.0, 9.0])
    ys = np.array([1.0, 1.0, 9.0, 9.0])
    v = np.concatenate([xs, ys])
    mem = np.array([0, 2, 0, 2], dtype=np.intp)  # two vertical nets at x=1
    nid = np.array([0, 0, 1, 1], dtype=np.intp)
    r = _rudy_ratio(v, 4, np.zeros(0), np.zeros(0), mem, nid, 2, 4, 0.0, 0.0, 20.0, 20.0, 1.0, 1.0, 1.0)
    assert r[0, :2].max() > 0
    assert r[3, :].max() == 0
