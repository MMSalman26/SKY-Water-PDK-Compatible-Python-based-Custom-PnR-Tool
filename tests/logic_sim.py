"""Tiny bit-parallel logic simulator used to check that netlist edits keep function."""

from __future__ import annotations

import random
from typing import Dict, List

from pnr_tool.opt.cells import signal_inputs, signal_outputs, truth_table


def simulate(design, seed: int = 1, width: int = 64, bias: float = 0.5) -> Dict[str, int]:
    """Values (``width`` random patterns per net) of every flop D input and output port."""
    lib = design.library["cells"]
    rng = random.Random(seed)
    mask = (1 << width) - 1

    def bits(r: random.Random) -> int:
        if bias == 0.5:
            return r.getrandbits(width)
        v = 0
        for b in range(width):
            if r.random() < bias:
                v |= 1 << b
        return v

    val: Dict[str, int] = {}
    # sources: input ports and flop outputs, named by stable keys
    for pname, p in sorted(design.ports.items()):
        if p.get("direction") == "input":
            val[pname] = bits(rng)
    for inst in sorted(design.cells):
        info = design.cells[inst]
        c = lib.get(info["cell_type"], {})
        if c.get("is_sequential"):
            for op in signal_outputs(c):
                n = info["pins"].get(op)
                if n:
                    r = random.Random(hash((inst, op)) & 0xFFFFFFFF ^ seed)
                    val[n] = bits(r)
    tables = {}
    pending = [i for i, inf in design.cells.items() if inf.get("pins") and not lib.get(inf["cell_type"], {}).get("is_sequential")]
    progress = True
    while pending and progress:
        progress = False
        rest: List[str] = []
        for inst in pending:
            info = design.cells[inst]
            ct = info["cell_type"]
            c = lib[ct]
            ins = signal_inputs(c)
            if any(info["pins"].get(p) not in val for p in ins if info["pins"].get(p)):
                rest.append(inst)
                continue
            for op in signal_outputs(c):
                key = (ct, op)
                if key not in tables:
                    tables[key] = truth_table(str(c["pins"][op].get("function") or ""), ins)
                tt = tables[key]
                n = info["pins"].get(op)
                if not n or tt is None:
                    continue
                out = 0
                vin = [val.get(info["pins"].get(p), 0) for p in ins]
                for b in range(width):
                    idx = 0
                    for k, v in enumerate(vin):
                        idx |= ((v >> b) & 1) << k
                    out |= tt[idx] << b
                val[n] = out & mask
            progress = True
        pending = rest
    res: Dict[str, int] = {}
    for inst, info in design.cells.items():
        c = lib.get(info["cell_type"], {})
        if c.get("is_sequential"):
            for p in signal_inputs(c):
                n = info["pins"].get(p)
                if n:
                    res[f"{inst}/{p}"] = val.get(n, -1)
    for pname, p in design.ports.items():
        if p.get("direction") == "output":
            res[pname] = val.get(p.get("net") or pname, -1)
    return res
