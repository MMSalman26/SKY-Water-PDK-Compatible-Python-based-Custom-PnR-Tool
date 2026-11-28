"""Record or check QoR baselines for reference designs.

    python scripts/qor_baseline.py            # print current QoR vs baseline
    python scripts/qor_baseline.py --update   # rewrite tests/qor/baseline.json

The pytest gate (tests/test_qor_baseline.py) fails when a metric regresses past
its tolerance, so every placement/routing/CTS change is measured.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASELINE = ROOT / "tests" / "qor" / "baseline.json"
DESIGNS = {
    # medium_design is tracked in git, so CI always has it; ALU.v is a local
    # (git-ignored) netlist and is skipped where it is missing.
    "medium_design": {
        "netlist": ROOT / "tests" / "fixtures" / "medium_design.v",
        "top": "medium_design",
        "clock_period_ns": 10.0,
    },
    "ALU": {"netlist": ROOT / "designs" / "alu" / "ALU.v", "top": "ALU", "clock_period_ns": 10.0},
}


def available(name: str) -> bool:
    return Path(DESIGNS[name]["netlist"]).exists()

# metric -> (direction, relative tolerance, absolute slack)
#   "min": lower is better, fails if value > base*(1+rel) + abs
#   "max": higher is better, fails if value < base - |base|*rel - abs
TOLERANCES = {
    "drc_short": ("min", 0.05, 20),
    "drc_open": ("min", 0.0, 2),
    "drc_total": ("min", 0.05, 50),
    "routing_fallbacks": ("min", 0.0, 0),
    "routing_overflow": ("min", 0.10, 5),
    "hpwl_um": ("min", 0.05, 0),
    "routed_wl_um": ("min", 0.05, 0),
    "via_count": ("min", 0.10, 0),
    "setup_wns_ps": ("max", 0.0, 25.0),
    "hold_wns_ps": ("max", 0.0, 25.0),
    "placement_overflow": ("min", 0.0, 0),
}


def measure(name: str, out_dir: Path) -> dict:
    from pnr_tool.pipeline.run import run_pipeline

    spec = DESIGNS[name]
    res = run_pipeline(
        spec["netlist"], top=spec["top"], out_dir=out_dir,
        clock_period_ns=spec["clock_period_ns"], fetch_if_missing=False,
        layout_images=False,
    )
    q = json.loads(Path(res["qor_path"]).read_text())
    c, m = q["checks"], q["metrics"]
    by_type = (q.get("drc_details") or {}).get("counts_by_type") or {}
    meta = res["design"].meta or {}
    return {
        "drc_short": int(by_type.get("short", 0)) + int(by_type.get("short_gcell", 0)),
        "drc_open": int(by_type.get("open", 0)),
        "drc_total": int(sum(by_type.values())),
        "routing_fallbacks": int(m.get("routing_fallback_count", 0)),
        "routing_overflow": int(meta.get("routing_overflow_total", 0) or 0),
        "hpwl_um": round(float(m.get("hpwl_um", 0.0)), 1),
        "routed_wl_um": round(float(m.get("routed_wl_um", 0.0)), 1),
        "via_count": int(m.get("via_count", 0)),
        "setup_wns_ps": round(float(c["sta"].get("setup_wns_ps", 0.0)), 1),
        "hold_wns_ps": round(float(c["sta"].get("hold_wns_ps", 0.0)), 1),
        "placement_overflow": int(meta.get("placement_overflow_cells", 0) or 0),
    }


def compare(base: dict, cur: dict) -> list:
    """Return a list of human-readable regressions."""
    bad = []
    for key, (direction, rel, slack) in TOLERANCES.items():
        if key not in base or key not in cur:
            continue
        b, v = float(base[key]), float(cur[key])
        if direction == "min":
            limit = b * (1 + rel) + slack
            if v > limit:
                bad.append(f"{key}: {v:g} > limit {limit:g} (baseline {b:g})")
        else:
            limit = b - abs(b) * rel - slack
            if v < limit:
                bad.append(f"{key}: {v:g} < limit {limit:g} (baseline {b:g})")
    return bad


def load_baseline() -> dict:
    return json.loads(BASELINE.read_text()) if BASELINE.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--design", action="append")
    args = ap.parse_args()
    base = load_baseline()
    rc = 0
    for name in args.design or list(DESIGNS):
        if not available(name):
            print(f"== {name}: netlist missing, skipped")
            continue
        with tempfile.TemporaryDirectory() as td:
            cur = measure(name, Path(td))
        old = base.get(name, {})
        print(f"== {name}")
        for k, v in cur.items():
            print(f"  {k:20s} {v!s:>12}   (baseline {old.get(k, '-')})")
        bad = compare(old, cur) if old else []
        for b in bad:
            print("  REGRESSION", b)
        rc |= bool(bad)
        if args.update:
            base[name] = cur
    if args.update:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(base, indent=2, sort_keys=True) + "\n")
        print("wrote", BASELINE)
        return 0
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
