"""Regression tests for the correctness fixes from the 2026-11 code review."""

from __future__ import annotations

from pathlib import Path

import pytest

from pnr_tool.algorithms.placement import ForceDirectedPlacement
from pnr_tool.checkers.sta import run_sta
from pnr_tool.config import load_config
from pnr_tool.design.graph import infer_drivers
from pnr_tool.io.verilog_parser import elaborate, parse_verilog_file
from pnr_tool.pdk.fetch import _builtin_sky130_tech
from pnr_tool.pdk.tech import _fill_builtin_rc, layer_rc_per_um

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


# --- Tech data -------------------------------------------------------------


def test_wire_resistance_is_sheet_over_width():
    tech = _builtin_sky130_tech()
    r1, _ = layer_rc_per_um(tech, "met1")
    assert r1 == pytest.approx(0.125 / 0.14, rel=1e-3)  # ~0.89 ohm/um, not 0.125
    r3, _ = layer_rc_per_um(tech, "met3")
    assert r3 == pytest.approx(0.047 / 0.30, rel=1e-3)
    # Twice the width -> half the resistance, twice the area cap.
    r1w, c1w = layer_rc_per_um(tech, "met1", 0.28)
    _, c1 = layer_rc_per_um(tech, "met1")
    assert r1w == pytest.approx(r1 / 2)
    assert c1w == pytest.approx(2 * c1)


def test_sky130_track_pitches():
    layers = _builtin_sky130_tech()["layers"]
    assert {k: layers[k]["pitch_um"] for k in ("met1", "met2", "met3", "met4", "met5")} == {
        "met1": 0.34,
        "met2": 0.46,
        "met3": 0.68,
        "met4": 0.92,
        "met5": 3.40,
    }


def test_stale_cached_tech_is_refreshed():
    old = {"layers": {"met1": {"pitch_um": 0.48, "r_per_um": 0.125, "width_um": 0.14}}}
    _fill_builtin_rc(old)
    assert old["layers"]["met1"]["pitch_um"] == 0.34
    assert layer_rc_per_um(old, "met1")[0] == pytest.approx(0.893, rel=1e-2)


# --- STA graph ---------------------------------------------------------------


def test_sta_register_feedback_is_not_a_loop(library_tech):
    design = _load(library_tech, "golden_feedback.v")
    cfg = load_config()
    design.instances = ForceDirectedPlacement().execute(design, cfg)
    design.routing = {}
    sta = run_sta(design, cfg, clock_period_ns=10.0)
    assert sta["loops_broken"] == 0
    # ff_b/D sits behind clk->q + three buffers; ff_a/D behind clk->q + nand.
    setup = {e["endpoint"]: e for e in sta["endpoints"] if e["check"] == "setup"}
    assert setup["u_ffb/D"]["arrival_ns"] > setup["u_ffa/D"]["arrival_ns"] > 0.0


# --- Placement legality ------------------------------------------------------


def _alu_like(library_tech):
    """Medium-sized netlist that exists without downloads."""
    return _load(library_tech, "golden_many_ff.v")


@pytest.mark.parametrize("placer", ["default", "random"])
def test_rows_flip_and_cells_snap_to_sites(library_tech, placer):
    from pnr_tool.algorithms.loader import load_placement
    from pnr_tool.algorithms.power_plan import plan_power
    from pnr_tool.algorithms.floorplan import estimate_die_area
    from pnr_tool.algorithms.tap_decap import insert_decaps, insert_taps

    design = _alu_like(library_tech)
    cfg = load_config()
    estimate_die_area(design, cfg)
    algo, _ = load_placement(placer)
    design.instances = algo.execute(design, cfg)
    insert_taps(design, cfg)
    insert_decaps(design, cfg)
    grid = plan_power(design, cfg)

    minx, miny = design.die_area[0], design.die_area[1]
    row_h, site = 2.72, 0.46
    for name, inst in design.instances.items():
        k = (inst["x"] - minx) / site
        assert abs(k - round(k)) < 1e-6, f"{name} off the site grid at x={inst['x']}"
        row = round((inst["y"] - miny) / row_h)
        assert inst["orientation"] == ("N" if row % 2 == 0 else "FS"), name

    rails = {round(s["y1"], 3): s["net"] for s in grid["segments"] if s.get("role") == "follow_pin"}
    assert rails[round(miny, 3)] == "VGND"  # bottom of an N row
    assert rails[round(miny + row_h, 3)] == "VPWR"


def test_flipped_cell_pins_are_mirrored(library_tech):
    from pnr_tool.algorithms.pins import instance_pin_xy

    design = _load(library_tech, "golden_seq.v")
    lib_h = 2.72
    design.instances = {
        "u_ff": {"x": 0.0, "y": 0.0, "orientation": "N", "width": 7.36, "height": lib_h},
    }
    _, y_n = instance_pin_xy(design, "u_ff", "D")
    design.instances["u_ff"]["orientation"] = "FS"
    _, y_fs = instance_pin_xy(design, "u_ff", "D")
    assert y_fs == pytest.approx(lib_h - y_n)


# --- Global router -----------------------------------------------------------


def _bare_design(die=(0.0, 0.0, 40.0, 40.0)):
    from pnr_tool.design.object import DesignObject

    d = DesignObject(name="r", die_area=die)
    d.tech = _builtin_sky130_tech()
    d.library = {"cells": {}}
    return d


def test_router_capacity_counts_tracks_per_layer():
    from pnr_tool.algorithms.routing import _layer_capacities

    d = _bare_design()
    gw = gh = 21
    cap_h, cap_v = _layer_capacities(
        d, {}, 2.0, gw, gh, gh - 1, ["met1", "met3"], ["met2", "met4"], avoid_power=False
    )
    # 2 um gcell: met1 0.34 -> 5-6 tracks, met3 0.68 -> 2-3, met2 0.46 -> 4-5, met4 0.92 -> 2-3
    assert 5 <= cap_h[0][gh + 5] <= 6
    assert 2 <= cap_h[1][gh + 5] <= 3
    assert 4 <= cap_v[0][5] <= 5
    assert 2 <= cap_v[1][5] <= 3


def test_power_strap_blocks_only_its_own_layer():
    from pnr_tool.algorithms.routing import _layer_capacities

    d = _bare_design()
    d.power_grid = {
        "segments": [
            {"net": "VGND", "layer": "met4", "x1": 10.0, "y1": 0.0, "x2": 10.0, "y2": 40.0, "width_um": 0.8}
        ]
    }
    gw = gh = 21
    free_h, free_v = _layer_capacities(d, {}, 2.0, gw, gh, gh - 1, ["met3"], ["met2", "met4"], False)
    cap_h, cap_v = _layer_capacities(d, {}, 2.0, gw, gh, gh - 1, ["met3"], ["met2", "met4"], True)
    col = 5 * (gh - 1) + 3  # gcell column x=10 um
    assert cap_v[1][col] < free_v[1][col]  # met4 loses tracks under the strap
    assert cap_v[0][col] == free_v[0][col]  # met2 is untouched
    assert cap_h == free_h  # horizontal layers untouched


def test_ripup_restores_the_layer_it_used():
    from pnr_tool.algorithms.routing import _commit_path, _rip_edges

    gh, gh_edges, n_h, n_v = 3, 2, 6, 6
    occ_h = [[0] * n_h, [0] * n_h]
    occ_v = [[0] * n_v, [0] * n_v]
    tot_h, tot_v = [0] * n_h, [0] * n_v
    caps_h = [[1] * n_h, [5] * n_h]
    caps_v = [[5] * n_v, [5] * n_v]
    path = [(0, 0), (1, 0), (2, 0)]
    first, _ = _commit_path(path, gh, gh_edges, occ_h, occ_v, tot_h, tot_v, caps_h, caps_v)
    second, _ = _commit_path(path, gh, gh_edges, occ_h, occ_v, tot_h, tot_v, caps_h, caps_v)
    _rip_edges(first, occ_h, occ_v, tot_h, tot_v)
    # What is left must be exactly the second path, on the layer it was given.
    for h, e, layer in second:
        assert occ_h[layer][e] == 1
        assert sum(occ_h[li][e] for li in range(2)) == tot_h[e] == 1


def test_track_assignment_separates_nets(library_tech):
    from pnr_tool.algorithms.routing import GlobalRouter

    design = _load(library_tech, "golden_many_ff.v")
    cfg = load_config()
    design.instances = ForceDirectedPlacement().execute(design, cfg)
    routing = GlobalRouter().execute(design, cfg)
    assert design.meta["routing_fallbacks"] == []
    seen = {}
    node_shares = []
    for net, segs in routing.items():
        for s in segs:
            if s.get("role") != "global":
                continue
            horiz = abs(s["y1"] - s["y2"]) < 1e-9
            key = (s["layer"], round(s["y1"] if horiz else s["x1"], 4), horiz)
            lo = min(s["x1"], s["x2"]) if horiz else min(s["y1"], s["y2"])
            hi = max(s["x1"], s["x2"]) if horiz else max(s["y1"], s["y2"])
            for other_net, olo, ohi in seen.get(key, []):
                if other_net != net and design.meta["routing_overflow_total"] == 0:
                    # Edge capacity is respected, so two nets may only meet inside
                    # the one gcell where one run ends and the other begins.
                    overlap = min(hi, ohi) - max(lo, olo)
                    assert overlap <= 2.0 + 1e-6, (net, other_net, key, overlap)
                    if overlap > 1e-6:
                        node_shares.append((net, other_net, key))
            seen.setdefault(key, []).append((net, lo, hi))
    assert len(node_shares) <= 2, node_shares


# --- STA exceptions ----------------------------------------------------------


def _sdc(false_paths):
    return {
        "clocks": [{"name": "clk", "period_ns": 10.0, "ports": ["clk"]}],
        "input_delays": [],
        "output_delays": [],
        "false_paths": false_paths,
        "multicycle": [],
        "uncertainty_ns": 0.05,
    }


def _cap_setup(sta):
    return [e for e in sta["endpoints"] if e["endpoint"] == "ff_cap/D" and e["check"] == "setup"]


def test_false_path_keeps_other_launch_points(library_tech):
    design = _load(library_tech, "golden_two_launch.v")
    cfg = load_config()
    design.instances = ForceDirectedPlacement().execute(design, cfg)
    design.routing = {}
    base = run_sta(design, cfg, clock_period_ns=10.0)
    (row_all,) = _cap_setup(base)
    assert row_all["launch"] == "ff_slow"

    cfg["sta"]["sdc"] = _sdc([{"from": ["ff_slow"], "to": ["ff_cap"]}])
    sta = run_sta(design, cfg, clock_period_ns=10.0)
    (row,) = _cap_setup(sta)  # endpoint still timed ...
    assert row["launch"] == "ff_fast"  # ... through the real path
    assert row["arrival_ns"] < row_all["arrival_ns"]
    assert sta["false_path_reruns"] == 1


def test_false_path_from_every_launch_drops_endpoint(library_tech):
    design = _load(library_tech, "golden_two_launch.v")
    cfg = load_config()
    design.instances = ForceDirectedPlacement().execute(design, cfg)
    design.routing = {}
    cfg["sta"]["sdc"] = _sdc([{"from": ["ff_slow", "ff_fast"], "to": ["ff_cap"]}])
    sta = run_sta(design, cfg, clock_period_ns=10.0)
    assert _cap_setup(sta) == []


# --- Power grid and IR -------------------------------------------------------


def test_pdn_mesh_taps_every_follow_pin_rail(library_tech):
    from pnr_tool.algorithms.floorplan import estimate_die_area
    from pnr_tool.algorithms.power_plan import plan_power
    from pnr_tool.checkers.ir_drop import run_ir_drop

    design = _alu_like(library_tech)
    cfg = load_config()
    estimate_die_area(design, cfg)
    design.instances = ForceDirectedPlacement().execute(design, cfg)
    grid = plan_power(design, cfg)
    straps = [s for s in grid["segments"] if s["role"] == "strap"]
    # Straps follow preferred directions and carry both nets.
    assert {(s["layer"], s["net"]) for s in straps} >= {
        ("met4", "VPWR"), ("met4", "VGND"), ("met5", "VPWR"), ("met5", "VGND")
    }
    assert all(abs(s["x1"] - s["x2"]) < 1e-9 for s in straps if s["layer"] == "met4")
    assert all(abs(s["y1"] - s["y2"]) < 1e-9 for s in straps if s["layer"] == "met5")
    design.routing = {}
    ir = run_ir_drop(design, cfg, clock_period_ns=10.0)
    assert "floating_nodes" in ir and int(ir["floating_nodes"]) == 0


def test_internal_power_comes_from_liberty(library_tech):
    library, _ = library_tech
    cell = library["cells"]["sky130_fd_sc_hd__dfxtp_1"]
    assert 0.0 < cell["internal_energy_pj"] < 1.0
    assert 0.0 < cell["clock_energy_pj"] < 1.0


def test_sta_propagates_rise_and_fall_separately(library_tech):
    """D of golden_seq sits behind one inverter: D rises when the input falls."""
    from pnr_tool.pdk.lib_parser import lookup_cell_delay

    design = _load(library_tech, "golden_seq.v")
    cfg = load_config()
    cfg["sta"]["use_ceff"] = False
    design.instances = ForceDirectedPlacement().execute(design, cfg)
    design.routing = {}
    sta = run_sta(design, cfg, clock_period_ns=10.0)
    (row,) = [e for e in sta["endpoints"] if e["endpoint"] == "u_ff/D" and e["check"] == "setup"]
    library = design.library
    inv_ss = library["corners"]["ss"]["sky130_fd_sc_hd__inv_2"]
    load = 0.0
    for pin in ("D",):
        load += library["cells"]["sky130_fd_sc_hd__dfxtp_1"]["pins"][pin]["capacitance"]
    # Wire RC is zero (unrouted, co-located cells contribute only HPWL fallback).
    d_rise, _ = lookup_cell_delay(inv_ss, "A", "Y", 0.05, load, "rise")
    d_fall, _ = lookup_cell_delay(inv_ss, "A", "Y", 0.05, load, "fall")
    assert row["arrival_rise_ns"] != row["arrival_fall_ns"]
    assert row["arrival_rise_ns"] == pytest.approx(d_rise, rel=0.25, abs=0.02)
    assert row["arrival_fall_ns"] == pytest.approx(d_fall, rel=0.25, abs=0.02)
