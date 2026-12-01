"""Compare two bench_runtime.py JSON results: runtimes and equivalence.

    python scripts/bench_compare.py before.json after.json
"""

from __future__ import annotations

import json
import sys


def _flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}{k}."))
    elif isinstance(d, list):
        out[prefix[:-1]] = json.dumps(d, sort_keys=True)
    else:
        out[prefix[:-1]] = d
    return out


def main() -> int:
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    print(f"{'stage':<12}{'before s':>10}{'after s':>10}{'speedup':>9}")
    for k, va in (a.get("timing_s") or {}).items():
        vb = (b.get("timing_s") or {}).get(k, 0.0)
        if va < 1e-3 and vb < 1e-3:
            continue
        sp = va / vb if vb > 0 else float("inf")
        print(f"{k:<12}{va:>10.2f}{vb:>10.2f}{sp:>8.1f}x")
    diffs = 0
    for sec in ("fingerprint", "files", "drc_counts", "checks", "metrics"):
        fa, fb = _flat(a.get(sec) or {}), _flat(b.get(sec) or {})
        for k in sorted(set(fa) | set(fb)):
            if fa.get(k) != fb.get(k):
                diffs += 1
                if diffs <= 40:
                    print(f"DIFF {sec}.{k}: {str(fa.get(k))[:80]} -> {str(fb.get(k))[:80]}")
    print("EQUIVALENT" if diffs == 0 else f"{diffs} differences")
    return 0 if diffs == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
