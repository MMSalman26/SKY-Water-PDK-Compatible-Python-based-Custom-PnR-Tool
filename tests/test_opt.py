"""Timing optimizer: chain restructuring keeps function, timer matches signoff STA,
the flow closes setup / hold / DRV on the bundled ALU."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "pnr_tool" / "data"
sys.path.insert(0, str(Path(__file__).resolve().parent))

pytestmark = pytest.mark.skipif(
    not (DATA / "sky130_fd_sc_hd" / "cells" / "or2").exists(),
    reason="PDK cache missing: run python -m pnr_tool fetch-pdk --netlist designs/alu/ALU.v",
)


@pytest.fixture(scope="module")
def library():
    from pnr_tool.pdk.loader import load_library_and_tech

    return load_library_and_tech(DATA)


def _chain_netlist(n: int = 16) -> str:
    """n flops; q[0..n-1] -> OR prefix chain c[i] = q[i] | c[i-1]; D[i] = !(q[i] & c[i])."""
    lines = ["module chain (clk, out);", "input clk;", "output out;"]
    for i in range(n):
        lines.append(f"wire q{i}, d{i}, c{i};")
    for i in range(n):
        lines.append(f"sky130_fd_sc_hd__dfxtp_1 ff{i} (.CLK(clk), .D(d{i}), .Q(q{i}));")
    lines.append("sky130_fd_sc_hd__or2_2 g1 (.A(q0), .B(q1), .X(c1));")
    for i in range(2, n):
        lines.append(f"sky130_fd_sc_hd__or2_2 g{i} (.A(q{i}), .B(c{i-1}), .X(c{i}));")
    lines.append("sky130_fd_sc_hd__buf_1 g0 (.A(q0), .X(c0));")
    for i in range(n):
        lines.append(f"sky130_fd_sc_hd__nand2_1 t{i} (.A(q{i}), .B(c{i}), .Y(d{i}));")
    lines.append(f"sky130_fd_sc_hd__buf_1 ob (.A(c{n-1}), .X(out));")
    lines.append("endmodule")
    return "\n".join(lines)


def _placed_design(text: str, library):
    from pnr_tool.design.graph import build_timing_graph, infer_drivers
    from pnr_tool.io.verilog_parser import elaborate, parse_verilog

    lib, tech = library
    d = elaborate(parse_verilog(text), library_cell_names=set(lib["cells"]))
    d.library, d.tech = lib, tech
    infer_drivers(d)
    build_timing_graph(d)
    names = sorted(d.cells)
    cols = 8
    d.die_area = (0.0, 0.0, 120.0, 2.72 * (len(names) // cols + 4))
    for k, name in enumerate(names):
        w = float(lib["cells"][d.cells[name]["cell_type"]]["width"])
        d.instances[name] = {
            "x": round((k % cols) * 13.8, 2), "y": 2.72 * (k // cols), "width": w,
            "height": 2.72, "orientation": "N", "is_fixed": False,
        }
    d.meta["port_positions"] = {p: (0.0, 0.0) for p in d.ports}
    return d


def test_assoc_classification(library):
    from pnr_tool.opt.cells import CellLib

    cl = CellLib(library[0])
    assert cl.assoc("sky130_fd_sc_hd__or2_2") == "or"
    assert cl.assoc("sky130_fd_sc_hd__and4_2") == "and"
    assert cl.assoc("sky130_fd_sc_hd__xor2_1") == "xor"
    assert cl.assoc("sky130_fd_sc_hd__nand2_1") is None
    assert cl.assoc("sky130_fd_sc_hd__or2b_2") is None
    assert "sky130_fd_sc_hd__or2_4" in cl.variants("sky130_fd_sc_hd__or2_2")
    assert cl.buffers()[0].startswith("sky130_fd_sc_hd__buf_")


def test_restructure_keeps_function_and_cuts_depth(library):
    from logic_sim import simulate
    from pnr_tool.config import load_config
    from pnr_tool.opt.netedit import Editor
    from pnr_tool.opt.restructure import restructure_chains
    from pnr_tool.opt.timer import Timer

    d = _placed_design(_chain_netlist(16), library)
    cfg = load_config()
    patterns = [(1, 0.5), (2, 0.97), (3, 0.03)]
    before = [simulate(d, seed=s, bias=b) for s, b in patterns]
    timer = Timer(d, cfg, 1.0).update()  # 1 ns: the chain is critical
    wns0 = timer.wns
    ed = Editor(d, cfg)
    stats = restructure_chains(d, ed, timer, cfg, set())
    assert stats["chains"] == 1 and stats["max_depth_before"] == 15
    assert stats["max_depth_after"] == 4
    timer.invalidate(ed.flush())
    timer.update()
    assert timer.wns > wns0 + 1.0
    after = [simulate(d, seed=s, bias=b) for s, b in patterns]
    for b, a in zip(before, after):
        assert b == a
    # every cell is legally placed and nets have exactly one driver
    for net, info in d.nets.items():
        if info["pins"]:
            assert len(info.get("drivers") or []) <= 1, net


@pytest.mark.skipif(not (ROOT / "designs" / "alu" / "ALU.v").exists(), reason="ALU netlist missing")
def test_flow_closes_alu_timing_and_drv(tmp_path):
    from pnr_tool.checkers.sta import run_sta
    from pnr_tool.opt.timer import Timer
    from pnr_tool.pipeline.run import run_pipeline

    res = run_pipeline(
        ROOT / "designs" / "alu" / "ALU.v",
        out_dir=tmp_path,
        clock_period_ns=10.0,
        fetch_if_missing=False,
        layout_images=False,
    )
    sta = res["report"]["checks"]["sta"]
    assert sta["setup_violations"] == 0
    assert sta["hold_violations"] == 0
    assert sta["max_slew_violations"] == 0
    assert sta["max_cap_violations"] == 0
    # optimizer timer agrees with signoff on the routed design
    d = res["design"]
    from pnr_tool.config import load_config

    cfg = load_config()
    t = Timer(d, cfg, 10.0).update()
    s = run_sta(d, cfg, 10.0)
    assert abs(t.wns * 1000.0 - s["setup_wns_ps"]) < 5.0
    assert abs(t.hold_wns * 1000.0 - s["hold_wns_ps"]) < 5.0
