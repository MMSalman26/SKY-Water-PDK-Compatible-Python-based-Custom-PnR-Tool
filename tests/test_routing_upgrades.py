"""Steiner-tree global routing, on-track pin access and via stacks."""

from __future__ import annotations

from pathlib import Path

import pytest

from pnr_tool.algorithms.placement import ForceDirectedPlacement
from pnr_tool.algorithms.routing import GlobalRouter, _grow_steiner_tree
from pnr_tool.checkers.drc import collect_drc_geometry, run_drc
from pnr_tool.config import load_config
from pnr_tool.design.graph import infer_drivers
from pnr_tool.design.object import DesignObject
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


def _manhattan(a, b):
    path = [a]
    x, y = a
    while x != b[0]:
        x += 1 if b[0] > x else -1
        path.append((x, y))
    while y != b[1]:
        y += 1 if b[1] > y else -1
        path.append((x, y))
    return path


def test_steiner_tree_taps_existing_wire():
    # A comb: driver at the left, sinks above a common trunk. Daisy-chaining
    # costs far more wire than tapping the trunk at Steiner points.
    terms = [(0, 4), (10, 4), (3, 8), (7, 0), (6, 8)]
    edges = []
    pieces, attach, fb = _grow_steiner_tree(
        terms, lambda a, b: (_manhattan(a, b), False), lambda p: (edges.extend(zip(p, p[1:])), p)[1], 50, 49
    )
    assert not fb
    tree_len = len(edges)
    chain_len = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(terms, terms[1:]))
    assert tree_len < chain_len
    # no edge committed twice
    norm = {tuple(sorted(e)) for e in edges}
    assert len(norm) == len(edges)
    # every terminal is on the tree
    nodes = {p for e in edges for p in e}
    assert set(terms) <= nodes
    assert any(a is not None or b is not None for a, b in attach)


def test_router_steiner_shorter_than_chain(library_tech):
    cfg = load_config()
    lens = {}
    for steiner in (False, True):
        design = _load(library_tech, "golden_many_ff.v")
        design.instances = ForceDirectedPlacement().execute(design, cfg)
        cfg["routing"]["steiner_trees"] = steiner
        routing = GlobalRouter().execute(design, cfg)
        lens[steiner] = sum(
            abs(s["x1"] - s["x2"]) + abs(s["y1"] - s["y2"])
            for segs in routing.values() for s in segs if s.get("role") == "global"
        )
        design.routing = routing
        opens = [v for v in run_drc(design, cfg)["violations"] if v["type"] == "open"]
        assert not opens, opens
    assert lens[True] < lens[False]


def test_pin_access_is_on_track_and_covers_pins(library_tech):
    cfg = load_config()
    design = _load(library_tech, "golden_many_ff.v")
    design.instances = ForceDirectedPlacement().execute(design, cfg)
    design.routing = GlobalRouter().execute(design, cfg)
    tech = design.tech
    p2, o2 = tech["layers"]["met2"]["pitch_um"], tech["layers"]["met2"]["offset_um"]
    n_vert = 0
    for segs in design.routing.values():
        for s in segs:
            if s.get("role") == "stub" and s["layer"] == "met2" and abs(s["x1"] - s["x2"]) < 1e-9:
                n_vert += 1
                k = (s["x1"] - o2) / p2
                assert abs(k - round(k)) < 1e-6, s
    assert n_vert > 0
    report = run_drc(design, cfg)
    pin_hits = [v for v in report["violations"] if v.get("rule") == "pin.enclosure"]
    assert not pin_hits, pin_hits[:3]
    assert design.meta["pin_access"]["pins"] > 0


def test_multi_layer_junction_becomes_via_stack():
    design = DesignObject(name="stack", die_area=(0, 0, 20, 20))
    design.tech = {
        "layers": {
            name: {"width_um": 0.14, "min_spacing_um": 0.14}
            for name in ("met1", "met2", "met3")
        },
        "via_size_um": 0.15,
    }
    design.library = {"cells": {}}
    design.routing = {
        "n0": [
            {"layer": "met1", "x1": 0.0, "y1": 2.0, "x2": 4.0, "y2": 2.0},
            {"layer": "met3", "x1": 4.0, "y1": 2.0, "x2": 9.0, "y2": 2.0},
        ]
    }
    geom = collect_drc_geometry(design, {})
    cuts = sorted(v.layer for v in geom["vias"])
    assert cuts == ["via_met1_met2", "via_met2_met3"]
    pads = [w for w in geom["wires"] if w.kind == "via_pad"]
    assert {p.layer for p in pads} == {"met1", "met2", "met3"}
