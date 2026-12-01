"""The C++ kernels must give exactly what the pure-Python fallbacks give."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from pnr_tool import native
from pnr_tool.algorithms import detail_route as dr
from pnr_tool.checkers import drc
from pnr_tool.pdk.lib_parser import _interpolate_nldm_np, interpolate_nldm
from pnr_tool.spatial import create_spatial_index

FIXTURES = Path(__file__).parent / "fixtures"
needs_native = pytest.mark.skipif(not native.available(), reason=native.status())


def _random_boxes(rng: random.Random, n: int, span: float = 50.0):
    out = []
    for _ in range(n):
        x, y = rng.uniform(0, span), rng.uniform(0, span)
        if rng.random() < 0.5:
            w, h = rng.uniform(0.1, 8.0), rng.uniform(0.1, 0.4)
        else:
            w, h = rng.uniform(0.1, 0.4), rng.uniform(0.1, 8.0)
        # snap some to a grid so touching / equal edges occur
        if rng.random() < 0.5:
            x, y, w, h = (round(v * 4) / 4 for v in (x, y, w, h))
        out.append((x, y, x + w, y + h))
    return out


@needs_native
@pytest.mark.parametrize("expand", [0.0, 0.14, 0.5])
def test_box_pairs_matches_rtree_sweep(expand):
    rng = random.Random(7)
    boxes = _random_boxes(rng, 600)
    rects = [drc.MetalRect(net=f"n{i % 13}", layer="met1", bbox=b, width_um=0.14) for i, b in enumerate(boxes)]
    ref = sorted(drc._sweep_pairs(rects, expand))
    I, J, G = native.native().box_pairs(np.array(boxes), expand)
    assert list(zip(I.tolist(), J.tolist())) == ref
    for i, j, g in zip(I.tolist(), J.tolist(), G.tolist()):
        assert g == drc.edge_gap(boxes[i], boxes[j])


@needs_native
def test_box_cross_pairs_matches_rtree():
    rng = random.Random(11)
    a, b = _random_boxes(rng, 300), _random_boxes(rng, 200)
    idx = create_spatial_index()
    for i, bb in enumerate(b):
        idx.insert(i, bb)
    ref = sorted((k, i) for k, q in enumerate(a) for i in idx.intersection(q))
    I, J = native.native().box_cross_pairs(np.array(a), np.array(b))
    assert list(zip(I.tolist(), J.tolist())) == ref


@needs_native
def test_py_round_matches_python():
    rng = random.Random(3)
    mod = native.native()
    vals = [rng.uniform(-500, 500) for _ in range(20000)] + [0.0, -0.0, 0.5e-6, 2.5e-5, 1e-7]
    vals += [round(rng.uniform(0, 500) / 0.46) * 0.46 + 0.23 for _ in range(5000)]
    for v in vals:
        for nd in (4, 6):
            assert mod.py_round(v, nd) == round(v, nd)


def test_interpolate_nldm_matches_numpy_reference():
    rng = random.Random(5)
    tables = [
        {"index_1": [0.01, 0.05, 0.2, 1.0], "index_2": [0.001, 0.01, 0.1],
         "values": [[rng.uniform(0, 2) for _ in range(3)] for _ in range(4)]},
        {"index_1": [0.1], "index_2": [0.2, 0.5], "values": [[1.0, 2.0]]},
        {"index_1": [0.1, 0.3], "index_2": [0.2], "values": [[1.0], [3.0]]},
        {"index_1": [0.1], "index_2": [0.2], "values": [[1.0]]},
    ]
    for t in tables:
        for _ in range(500):
            s = rng.choice([rng.uniform(-1, 3), rng.choice(t["index_1"]), 0.0])
            ld = rng.choice([rng.uniform(-0.1, 0.6), rng.choice(t["index_2"]), 0.0])
            assert interpolate_nldm(t, s, ld) == _interpolate_nldm_np(t, s, ld)


def _routed_design(library_tech, tmp_path):
    from pnr_tool.pipeline.run import run_pipeline

    res = run_pipeline(
        FIXTURES / "medium_design.v", top="medium_design", out_dir=tmp_path,
        fetch_if_missing=False, layout_images=False,
        routing_algo="global",  # exercises the global router's access stubs
    )
    return res["design"]


@needs_native
def test_native_drc_and_stubs_match_python(library_tech, tmp_path, monkeypatch):
    design = _routed_design(library_tech, tmp_path)
    from pnr_tool.config import load_config

    cfg = load_config()
    nat = drc.run_drc(design, cfg)
    monkeypatch.setattr(drc, "_native_mod", lambda: None)
    py = drc.run_drc(design, cfg)
    assert nat["counts_by_type"] == py["counts_by_type"]
    assert nat["violation_count"] == py["violation_count"]

    # pin-access stubs: C++ search vs Python search, call by call
    tech = design.tech
    py_occ, nat_occ = dr._Occupancy(tech), dr._NativeOccupancy(native.native(), tech)
    rng = random.Random(1)
    nets = [n for n, s in design.routing.items() if s][:300]
    for net in nets:
        for s in design.routing[net]:
            if s.get("role") == "global":
                py_occ.add_seg(net, s)
                nat_occ.add_seg(net, s)
    checked = 0
    for net in nets:
        wires = [s for s in design.routing[net] if s.get("role") == "global" and dr._dir(s) is not None]
        pins = design.nets.get(net, {}).get("pins", [])
        if not wires:
            continue
        for inst, pin in pins:
            acc = dr._access_points(design, inst, pin)
            if not acc:
                continue
            targets = rng.sample(wires, min(len(wires), 3))
            a = py_occ.best_stub(net, acc, targets)
            b = nat_occ.best_stub(net, acc, targets)
            assert json.dumps(a) == json.dumps(b)
            checked += 1
            if a is not None:
                for leg in a[1]:
                    py_occ.add_seg(net, leg)
                    nat_occ.add_seg(net, leg)
    assert checked > 50


def test_fast_pattern_route_matches_reference():
    from pnr_tool.algorithms.routing import GlobalRouter

    rng = random.Random(9)
    gw, gh = 30, 25
    gh_edges = gh - 1
    n_h, n_v = (gw - 1) * gh, gw * gh_edges
    for _ in range(300):
        total_h = [rng.randint(0, 6) for _ in range(n_h)]
        total_v = [rng.randint(0, 6) for _ in range(n_v)]
        cap_h = [rng.randint(2, 6) for _ in range(n_h)]
        cap_v = [rng.randint(2, 6) for _ in range(n_v)]
        src = (rng.randrange(gw), rng.randrange(gh))
        dst = (rng.randrange(gw), rng.randrange(gh))
        if rng.random() < 0.2:
            dst = (src[0], dst[1])
        args = (src, dst, gw, gh, gh_edges, total_h, total_v, cap_h, cap_v, rng.choice([4.0, 6.0]))
        assert GlobalRouter._pattern_route_fast(*args) == GlobalRouter._pattern_route(*args)
