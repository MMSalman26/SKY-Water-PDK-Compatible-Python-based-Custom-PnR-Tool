"""ePlace-style global placement, Abacus legalization, CTS balancing, propagated clock."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pnr_tool.algorithms.abacus import abacus_legalize
from pnr_tool.algorithms.eplace import ElectrostaticPlacement, _Density, _wa_grad
from pnr_tool.algorithms.loader import load_placement
from pnr_tool.algorithms.placement import ForceDirectedPlacement
from pnr_tool.algorithms.rows import orientation_for_y
from pnr_tool.config import load_config
from pnr_tool.design.graph import infer_drivers
from pnr_tool.io.verilog_parser import elaborate, parse_verilog_file

FIXTURES = Path(__file__).parent / "fixtures"


def _load(library_tech, name: str):
    library, tech = library_tech
    design = elaborate(
        parse_verilog_file(FIXTURES / name), library_cell_names=set(library["cells"])
    )
    design.library = library
    design.tech = tech
    infer_drivers(design)
    return design


def _hpwl(design, instances):
    total = 0.0
    for ninfo in design.nets.values():
        pts = [
            (instances[i]["x"] + instances[i]["width"] / 2, instances[i]["y"])
            for i, _p in ninfo.get("pins", []) if i in instances
        ]
        if len(pts) >= 2:
            xs, ys = zip(*pts)
            total += max(xs) - min(xs) + max(ys) - min(ys)
    return total


def _assert_legal(design, instances, site=0.46, row_h=2.72):
    minx, miny, maxx, maxy = design.die_area
    rows = {}
    for name, inst in instances.items():
        k = (inst["x"] - minx) / site
        assert abs(k - round(k)) < 1e-6, (name, inst["x"])
        r = (inst["y"] - miny) / row_h
        assert abs(r - round(r)) < 1e-6, (name, inst["y"])
        assert inst["orientation"] == orientation_for_y(inst["y"], miny, row_h)
        assert minx - 1e-6 <= inst["x"] and inst["x"] + inst["width"] <= maxx + 1e-6
        rows.setdefault(round(r), []).append((inst["x"], inst["x"] + inst["width"], name))
    for spans in rows.values():
        spans.sort()
        for (a0, a1, an), (b0, b1, bn) in zip(spans, spans[1:]):
            assert a1 <= b0 + 1e-6, (an, bn)


def test_wa_gradient_matches_finite_difference():
    rng = np.random.default_rng(1)
    coord = rng.uniform(0, 20, 7)
    mem = np.array([0, 1, 2, 2, 3, 4, 5, 6, 0])
    nid = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    g, w0 = _wa_grad(coord, mem, nid, 3, gamma=2.0)
    for i in range(len(coord)):
        c = coord.copy()
        c[i] += 1e-6
        _g, w1 = _wa_grad(c, mem, nid, 3, gamma=2.0)
        assert (w1 - w0) / 1e-6 == pytest.approx(g[i], rel=1e-3, abs=1e-5)


def test_density_field_pushes_cells_apart():
    # two cells on top of each other: the density gradient points them apart
    dens = _Density(16, 0.0, 0.0, 32.0, 32.0, np.array([2.0, 2.0]), np.array([2.0, 2.0]), 0.1)
    _e, g = dens.grad(np.array([15.0, 17.0]), np.array([16.0, 16.0]))
    # gradient descent moves along -g: the left cell left, the right cell right
    assert -g[0] < 0 < -g[1]


def test_abacus_keeps_cells_near_global_position():
    xs = np.array([0.0, 0.1, 0.2, 10.0])
    ys = np.zeros(4)
    widths = np.array([0.92, 0.92, 0.92, 0.46])
    lx, ly, over = abacus_legalize(xs, ys, widths, 0.0, 0.0, 20.24, 2.72, 2, 0.46)
    assert over == 0
    # the lone far cell stays put instead of being packed against the others
    assert lx[3] == pytest.approx(10.12, abs=0.46)
    # no overlaps
    order = np.argsort(lx)
    for a, b in zip(order, order[1:]):
        if ly[a] == ly[b]:
            assert lx[a] + widths[a] <= lx[b] + 1e-9


def test_eplace_is_legal_and_beats_force_directed(library_tech):
    cfg = load_config()
    fd = _load(library_tech, "medium_design.v")
    fd_inst = ForceDirectedPlacement().execute(fd, cfg)
    ep = _load(library_tech, "medium_design.v")
    ep_inst = ElectrostaticPlacement().execute(ep, cfg)
    _assert_legal(ep, ep_inst)
    assert ep.meta["placement_overflow_cells"] == 0
    assert ep.meta["eplace"]["overflow"] < 0.2
    assert _hpwl(ep, ep_inst) < _hpwl(fd, fd_inst)


def test_eplace_alias():
    placer, pid = load_placement("eplace")
    assert isinstance(placer, ElectrostaticPlacement)


def test_force_directed_abacus_option_is_legal(library_tech):
    cfg = load_config()
    cfg["placement"]["legalizer"] = "abacus"
    d = _load(library_tech, "medium_design.v")
    inst = ForceDirectedPlacement().execute(d, cfg)
    _assert_legal(d, inst)


def test_propagated_clock_walks_existing_buffers(library_tech):
    from pnr_tool.algorithms.clock_opt import HTreeClockOpt
    from pnr_tool.checkers.sta import _propagated_clock

    cfg = load_config()
    cfg["cts"]["max_fanout"] = 4
    d = _load(library_tech, "golden_many_ff.v")
    d.instances = ElectrostaticPlacement().execute(d, cfg)
    tree = HTreeClockOpt().execute(d, cfg)
    d.clock_tree = tree
    infer_drivers(d)
    prop = _propagated_clock(d)
    flops = [i for i in d.cells if i.startswith("ff")]
    assert flops and all(i in prop["lat"] for i in flops)
    # every flop sees at least two buffer stages (leaf + root) and a real delay
    for f in flops:
        assert len(prop["path"][f]) >= 3
        assert prop["lat"][f] > 0.05
    bal = next(iter(tree["clock_nets"].values()))["balance"]
    assert bal["skew_after_ns"] <= bal["skew_before_ns"] + 1e-9
