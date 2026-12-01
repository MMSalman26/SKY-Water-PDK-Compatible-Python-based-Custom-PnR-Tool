"""Pipeline entry point for the optimizer."""

from __future__ import annotations

import time
from typing import Any, Dict, Set

from pnr_tool.design.object import DesignObject
from pnr_tool.opt.cells import CellLib
from pnr_tool.opt.netedit import Editor
from pnr_tool.opt.repair import repair_design, repair_hold, repair_setup
from pnr_tool.opt.restructure import restructure_chains
from pnr_tool.opt.timer import Timer

STAGES = ("post_place", "post_cts", "post_route")


def clock_nets(design: DesignObject) -> Set[str]:
    """Nets of the clock network: never buffered, resized or restructured by data repair."""
    from pnr_tool.algorithms.clock_opt import find_clock_roots

    out: Set[str] = set()
    lib = design.library.get("cells", {})
    for net, ninfo in design.nets.items():
        for inst, pin in ninfo.get("pins", []):
            if inst.startswith("PORT:") or inst not in design.cells:
                continue
            pinfo = lib.get(design.cells[inst]["cell_type"], {}).get("pins", {}).get(pin, {})
            if pinfo.get("is_clock"):
                out.add(net)
                break
    try:
        roots = find_clock_roots(design)
    except Exception:  # pragma: no cover - defensive
        roots = {}
    out |= set(roots)
    for info in roots.values():
        for b in info.get("existing_buffers", []):
            out |= {n for n in (design.cells.get(b, {}).get("pins") or {}).values() if n}
    for name, b in ((design.clock_tree or {}).get("new_buffers") or {}).items():
        out |= {n for n in (design.cells.get(name, {}).get("pins") or {}).values() if n}
    return out


def _net_weights(design: DesignObject, timer: Timer, config: Dict[str, Any]) -> Dict[str, float]:
    """Timing-driven placement weights: 1 + w * criticality on nets near the worst slack."""
    ocfg = config.get("opt", {}) or {}
    w_max = float(ocfg.get("net_weight_max", 4.0))
    wns = min(timer.wns, 0.0)
    span = max(0.1 * timer.period, -wns, 1e-3)
    out: Dict[str, float] = {}
    for net in design.nets:
        s = timer.net_slack(net)
        if s == float("inf"):
            continue
        crit = (wns + span - s) / span  # 1 at WNS, 0 at WNS + span
        if crit > 0:
            out[net] = round(1.0 + (w_max - 1.0) * min(1.0, crit) ** 2, 3)
    return out


def optimize(design: DesignObject, config: Dict[str, Any], stage: str, clock_period_ns: float) -> Dict[str, Any]:
    """Run the optimization steps of ``stage``; returns a summary (also in design.meta)."""
    ocfg = config.get("opt", {}) or {}
    if not bool(ocfg.get("enable", True)) or stage not in (ocfg.get("stages") or STAGES):
        return {"skipped": True}
    t0 = time.perf_counter()
    lib = CellLib(design.library)
    timer = Timer(design, config, clock_period_ns, lib)
    ed = Editor(design, config, lib)
    skip = clock_nets(design)
    summary: Dict[str, Any] = {"stage": stage}
    timer.update()
    summary["start"] = timer.summary()

    if stage == "post_place":
        if bool(ocfg.get("restructure", True)):
            summary["restructure"] = restructure_chains(design, ed, timer, config, skip)
            timer.invalidate(ed.flush())
            timer.update()
        summary["design_rules"] = repair_design(design, ed, timer, config, skip)
        summary["setup"] = repair_setup(design, ed, timer, config, skip, allow_buffering=True, size_flops=True)
        if bool(ocfg.get("net_weights", True)):
            design.meta["net_weights"] = _net_weights(design, timer, config)
            summary["weighted_nets"] = len(design.meta["net_weights"])
    elif stage == "post_cts":
        summary["design_rules"] = repair_design(design, ed, timer, config, skip)
        summary["setup"] = repair_setup(design, ed, timer, config, skip, allow_buffering=True, size_flops=False)
        if bool(ocfg.get("hold", True)):
            summary["hold"] = repair_hold(design, ed, timer, config, skip)
    elif stage == "post_route":
        summary["design_rules"] = repair_design(design, ed, timer, config, skip)
        summary["setup"] = repair_setup(design, ed, timer, config, skip, allow_buffering=True, size_flops=False)
        if bool(ocfg.get("hold", True)):
            summary["hold"] = repair_hold(design, ed, timer, config, skip)

    changed = ed.finish()
    design.meta.setdefault("opt", {})["eco_nets"] = sorted(n for n in changed if n in design.nets) if stage == "post_route" else []
    timer.update()
    summary["end"] = timer.summary()
    summary["changed_nets"] = len(changed)
    summary["rerouted_nets"] = len(ed.rerouted)
    summary["decaps_removed"] = ed.removed_decaps
    summary["unplaced_cells"] = ed.unplaced
    summary["cells"] = sum(1 for c in design.cells.values() if c.get("pins"))
    summary["runtime_s"] = round(time.perf_counter() - t0, 2)
    design.meta.setdefault("opt", {})[stage] = summary
    return summary
