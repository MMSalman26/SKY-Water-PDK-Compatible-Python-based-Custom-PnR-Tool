"""Per-stage runtime benchmark + equivalence fingerprint.

    python scripts/bench_runtime.py --design alu --out bench/alu_before.json [--profile prof.out]

Writes stage timings, QoR checks and SHA-1 fingerprints of the placement,
clock tree and routing so two runs (before/after an optimisation) can be
compared for bit-level equivalence with scripts/bench_compare.py.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DESIGNS = {
    "mux41": dict(netlist="designs/mux41/mux41.gl.v", top="mux41", clock_period_ns=10.0),
    "matmul44": dict(netlist="designs/matmul44/matmul44.gl.v", top="matmul44", clock_period_ns=10.0),
    "medium": dict(netlist="tests/fixtures/medium_design.v", top="medium_design", clock_period_ns=10.0),
    "alu": dict(netlist="designs/alu/ALU.v", top="ALU", clock_period_ns=10.0),
    "picorv32a": dict(netlist="designs/picorv32a/picorv32a.synthesis.v", top="picorv32a",
                      clock_period_ns=24.0, config="designs/picorv32a/config.yaml"),
}


def _canon(obj, nd=6):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {str(k): _canon(v, nd) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canon(v, nd) for v in obj]
    if isinstance(obj, set):
        return sorted(_canon(v, nd) for v in obj)
    if hasattr(obj, "tolist"):
        return _canon(obj.tolist(), nd)
    return obj


def _sha(obj) -> str:
    return hashlib.sha1(json.dumps(_canon(obj), default=str, sort_keys=True).encode()).hexdigest()[:16]


def fingerprint(design) -> dict:
    cells = {n: (c.get("x"), c.get("y"), c.get("orient"), c.get("type")) for n, c in design.cells.items()}
    return {
        "cells": _sha(cells),
        "clock_tree": _sha(design.clock_tree),
        "routing": _sha(design.routing),
        "power_grid": _sha(design.power_grid),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=list(DESIGNS))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", type=Path, default=None)
    args = ap.parse_args()
    spec = DESIGNS[args.design]
    from pnr_tool.pipeline.run import run_pipeline

    with tempfile.TemporaryDirectory() as td:
        kw = dict(top=spec["top"], out_dir=Path(td), clock_period_ns=spec["clock_period_ns"],
                  fetch_if_missing=False, layout_images=False,
                  config_path=(ROOT / spec["config"]) if spec.get("config") else None)
        if args.profile:
            prof = cProfile.Profile()
            res = prof.runcall(run_pipeline, ROOT / spec["netlist"], **kw)
            prof.dump_stats(str(args.profile))
        else:
            res = run_pipeline(ROOT / spec["netlist"], **kw)
        rep = res["report"]
        files = {}
        for f in sorted(Path(td).rglob("*")):
            if f.is_file() and f.suffix in (".cif", ".spef", ".sp", ".def", ".v", ".csv"):
                files[str(f.relative_to(td))] = hashlib.sha1(f.read_bytes()).hexdigest()[:16]
        out = {
            "design": args.design,
            "timing_s": rep.get("timing_s"),
            "fingerprint": fingerprint(res["design"]),
            "files": files,
            "checks": rep.get("checks"),
            "metrics": rep.get("metrics"),
            "drc_counts": (rep.get("drc_details") or {}).get("counts_by_type"),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_canon(out, 9), indent=1, default=str))
    print(json.dumps(out["timing_s"], indent=1))
    print(json.dumps(out["fingerprint"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
