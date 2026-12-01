"""layout_view.json export: pins + cell metadata."""

from __future__ import annotations

from pnr_tool.design.object import DesignObject
from pnr_tool.report.layout_data import build_layout_view, _parse_cell_meta


def test_parse_cell_meta_drive_strength():
    meta = _parse_cell_meta("sky130_fd_sc_hd__inv_2")
    assert meta["kind"] == "inv"
    assert meta["family"] == "inv"
    assert meta["drive_strength"] == 2


def test_layout_view_includes_pins_and_meta():
    design = DesignObject(name="pinme", die_area=(0.0, 0.0, 20.0, 10.88))
    design.library = {
        "cells": {
            "sky130_fd_sc_hd__inv_2": {
                "width": 1.38,
                "height": 2.72,
                "pins": {
                    "A": {
                        "direction": "input",
                        "use": "SIGNAL",
                        "rects": [{"layer": "li1", "x1": 0.1, "y1": 1.0, "x2": 0.4, "y2": 1.3}],
                    },
                    "Y": {
                        "direction": "output",
                        "use": "SIGNAL",
                        "rects": [{"layer": "li1", "x1": 0.9, "y1": 1.0, "x2": 1.2, "y2": 1.3}],
                    },
                    "VPWR": {"direction": "inout", "use": "POWER", "rects": []},
                },
            }
        }
    }
    design.cells = {"u0": {"cell_type": "sky130_fd_sc_hd__inv_2", "pins": {}}}
    design.instances = {
        "u0": {"x": 2.0, "y": 1.0, "orientation": "N", "is_fixed": False, "width": 1.38, "height": 2.72}
    }
    view = build_layout_view(design, stage="placement")
    assert view["schema"] == 2
    cell = view["cells"][0]
    assert cell["kind"] == "inv"
    assert cell["drive_strength"] == 2
    assert cell["cell_type"].endswith("inv_2")
    names = {p["name"] for p in cell["pins"]}
    assert "A" in names and "Y" in names
    a = next(p for p in cell["pins"] if p["name"] == "A")
    assert abs(a["x"] - (2.0 + 0.25)) < 1e-6
    assert a["direction"] == "input"


def test_html_report_embeds_layout_lazily(tmp_path):
    """Stage layouts go into their own JSON blocks, not the main report JSON."""
    import json

    from pnr_tool.report.html_report import generate_from_runs

    run = tmp_path / "runs" / "d"
    run.mkdir(parents=True)
    (run / "d.qor.json").write_text(json.dumps({"design": "d", "metrics": {}}), encoding="utf-8")
    view = {
        "schema": 2, "design": "d", "stage": "routing", "die_area": [0, 0, 10, 10],
        "cells": [{"name": "u</script>0", "x": 1, "y": 1, "w": 1, "h": 2.72, "pins": []}],
        "ports": [], "segments": [], "power_segments": [],
    }
    (run / "layout_view.json").write_text(json.dumps(view), encoding="utf-8")
    (run / "layout_view_placement.json").write_text(json.dumps(view), encoding="utf-8")
    out = generate_from_runs(tmp_path / "runs")
    html = out.read_text(encoding="utf-8")
    assert 'id="layout-view-0-routing"' in html
    assert 'id="layout-view-0-placement"' in html
    assert '"_layout_embedded_ids"' in html
    assert "u</script>0" not in html  # escaped inside the JSON block
    main = html.split("const EMBEDDED = ", 1)[1].split(";\n", 1)[0]
    assert "_layout_embedded\"" not in main and "u\\u003c/script>0" not in main


def test_layout_view_rounds_coordinates():
    design = DesignObject(name="r", die_area=(0.0, 0.0, 10.0, 10.0))
    design.cells = {"u0": {"cell_type": "inv"}}
    design.library = {"cells": {"inv": {"width": 1.38, "height": 2.72}}}
    design.instances = {"u0": {"x": 1.123456789, "y": 2.0000000001, "width": 1.38, "height": 2.72}}
    design.routing = {"n": [{"layer": "met1", "x1": 0.1 + 0.2, "y1": 0, "x2": 5, "y2": 0}]}
    view = build_layout_view(design, stage="routing")
    assert view["cells"][0]["x"] == 1.1235
    assert view["cells"][0]["y"] == 2.0
    assert view["segments"][0]["x1"] == 0.3
