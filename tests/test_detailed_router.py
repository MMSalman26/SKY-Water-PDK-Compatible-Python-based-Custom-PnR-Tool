"""Track-grid detailed router: rule derivation, clean DRC, native/Python parity, ECO."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from pnr_tool import native
from pnr_tool.algorithms import droute as D
from pnr_tool.checkers.drc import run_drc
from pnr_tool.config import load_config
from pnr_tool.pipeline.run import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"

SIGNAL_RULES = ("short", "spacing", "open", "enclosure", "via", "min_width", "offgrid", "obs_short")


def _signal_hits(drc: dict) -> list:
    """Violations that involve routed signal nets (power-grid self-crossings excluded)."""
    out = []
    for v in drc["violations"]:
        if v["type"] not in SIGNAL_RULES:
            continue
        nets = {v.get("net"), v.get("net_a"), v.get("net_b")} - {None}
        if nets and nets <= {"VPWR", "VGND"}:
            continue
        out.append(v)
    return out


@pytest.fixture(scope="module")
def routed_small(pdk_cache, tmp_path_factory):
    out = tmp_path_factory.mktemp("droute_small")
    res = run_pipeline(
        FIXTURES / "golden_many_ff.v",
        out_dir=out,
        clock_period_ns=10.0,
        fetch_if_missing=False,
        layout_images=False,
    )
    return res, out


def test_rules_from_tech(library_tech):
    _lib, tech = library_tech

    class _D:
        pass

    d = _D()
    d.tech = tech
    d.die_area = (0.0, 0.0, 50.0, 50.0)
    g = D.RouteGrid(d, D._dcfg({}))
    m1, m2, m3, m4 = (g.by_name[n] for n in ("met1", "met2", "met3", "met4"))
    # base grid = met2 x-pitch by met1 y-pitch; upper layers use every 2nd track
    assert (g.dx, g.dy) == (0.46, 0.34)
    assert (m3.tstride, m4.tstride) == (2, 2)
    # met1 via pads (0.25) on neighbouring tracks (0.34) are too close; wires are not
    assert (0, 1) in m1.via_cross and (0, -1) in m1.via_cross
    # met2 nodes are 0.34 apart: two nets need a free node between their ends
    assert m2.excl == 1 and m3.excl == 1
    assert m4.excl == 0


def test_default_router_is_detailed(routed_small):
    res, _out = routed_small
    assert res["algorithms"]["routing"] == "default"
    design = res["design"]
    assert "detail_route" in design.meta
    roles = {s.get("role") for segs in design.routing.values() for s in segs}
    assert "global" not in roles


def test_small_design_routes_drc_clean(routed_small):
    res, _out = routed_small
    design = res["design"]
    cfg = load_config()
    cfg.setdefault("drc", {})["max_report"] = 100000
    drc = run_drc(design, cfg)
    hits = _signal_hits(drc)
    assert hits == [], hits[:5]
    assert design.meta["detail_route"]["conflict_nodes"] == 0
    assert not design.meta["routing_fallbacks"]


@pytest.mark.skipif(not native.droute(), reason="native detailed-router kernel not built")
def test_native_matches_python(routed_small):
    res, _out = routed_small
    design = res["design"]
    cfg = load_config()
    nets = D._routable_nets(design)
    a = D._Job(copy.deepcopy(design), cfg, nets, {}, force_python=False).run()
    b = D._Job(copy.deepcopy(design), cfg, nets, {}, force_python=True).run()
    assert a == b


def test_route_nets_keeps_other_geometry(routed_small):
    res, _out = routed_small
    design = res["design"]
    cfg = load_config()
    before = {n: [dict(s) for s in segs] for n, segs in design.routing.items()}
    victims = sorted(before)[:3]
    D.route_nets(design, cfg, victims)
    for n, segs in before.items():
        if n not in victims:
            assert design.routing[n] == segs
    for n in victims:
        assert design.routing.get(n)
    cfg.setdefault("drc", {})["max_report"] = 100000
    assert _signal_hits(run_drc(design, cfg)) == []
