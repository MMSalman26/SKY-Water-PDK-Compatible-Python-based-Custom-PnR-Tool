"""Fixes from the PicoRV32 timing + DRC clean-up (SDC I/O delays, same-net
notch check, track-range helper, router repair entry point)."""

import random

import numpy as np

from pnr_tool.algorithms.droute import DEFAULTS, _Blocker, repair_drc
from pnr_tool.checkers.drc import _gap_filled
from pnr_tool.checkers.sdc import (
    parse_sdc_text,
    port_input_delay_ns,
    port_output_delay_ns,
    with_default_io_delays,
)


def test_sdc_keeps_bus_indices_and_evaluates_expr():
    sdc = parse_sdc_text(
        "create_clock -name clk -period 25 [get_ports clk]\n"
        "set_input_delay -clock clk [expr {0.2 * 25}] [get_ports {a[0] irq[31]}]\n"
        "set_output_delay 3.5 -clock clk [get_ports x[1]]\n"
    )
    ind = sdc["input_delays"][0]
    assert ind["ports"] == ["a[0]", "irq[31]"]
    assert abs(ind["delay_ns"] - 5.0) < 1e-12
    assert sdc["output_delays"][0]["ports"] == ["x[1]"]
    assert sdc["output_delays"][0]["delay_ns"] == 3.5
    assert sdc["clocks"][0]["ports"] == ["clk"]


def test_io_delay_fraction_defaults():
    base = parse_sdc_text("set_input_delay -clock clk 1.0 [get_ports a]\n")
    sdc = with_default_io_delays(base, {"sta": {"io_delay_fraction": 0.2}}, 25.0)
    assert port_input_delay_ns(sdc, "a") == 1.0  # explicit value wins
    assert abs(port_input_delay_ns(sdc, "b") - 5.0) < 1e-12
    assert abs(port_output_delay_ns(sdc, "y") - 5.0) < 1e-12
    assert with_default_io_delays(base, {"sta": {}}, 25.0) is base


def test_same_net_gap_covered_by_wire_is_not_a_notch():
    pad_a = (0.0, 0.0, 1.6, 1.6)
    pad_b = (1.84, 0.0, 3.44, 1.6)
    wire = (0.0, 0.0, 3.44, 1.6)
    assert _gap_filled(pad_a, pad_b, [pad_a, pad_b, wire])
    assert not _gap_filled(pad_a, pad_b, [pad_a, pad_b])


def test_blocker_range_matches_searchsorted():
    xs = 0.23 + np.arange(400) * 0.46
    lst = xs.tolist()
    rng = random.Random(7)
    for _ in range(20000):
        lo = rng.uniform(-3, 190)
        hi = lo + rng.uniform(0, 3)
        if rng.random() < 0.3:
            lo, hi = xs[rng.randrange(400)], xs[rng.randrange(400)]
        want = (int(np.searchsorted(xs, lo, side="right")), int(np.searchsorted(xs, hi, side="left")))
        assert _Blocker._range(lst, lo, hi) == want


def test_repair_defaults_present():
    for key in ("repair_passes", "repair_orders", "repair_margin_um", "repair_neighbour_um"):
        assert key in DEFAULTS
    assert callable(repair_drc)
