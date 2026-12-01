"""Library views the optimizer needs: sizing families, buffers, delay cells, logic functions."""

from __future__ import annotations

import itertools
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from pnr_tool.pdk.hd_cells import split_stem

_POWER = frozenset({"VGND", "VPWR", "VNB", "VPB", "VDD", "VSS", "VPWRA", "VGNDA", "KAPWR", "LOWLVPWR"})


def family_of(name: str) -> str:
    """Drive-strength family: ``sky130_fd_sc_hd__or2_2`` -> ``sky130_fd_sc_hd__or2``."""
    parts = split_stem(name)
    if parts is not None:
        return name[: -(len(str(parts[1])) + 1)]
    head, _, tail = name.rpartition("_")
    return head if head and tail.isdigit() else name


def drive_of(name: str) -> int:
    tail = name.rpartition("_")[2]
    return int(tail) if tail.isdigit() else 1


def signal_inputs(cell: Dict[str, Any]) -> List[str]:
    return [
        p
        for p, i in (cell.get("pins") or {}).items()
        if i.get("direction") == "input" and p not in _POWER and str(i.get("use", "SIGNAL")).upper() == "SIGNAL"
    ]


def signal_outputs(cell: Dict[str, Any]) -> List[str]:
    return [
        p
        for p, i in (cell.get("pins") or {}).items()
        if i.get("direction") in ("output", "inout") and p not in _POWER
    ]


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[!&|^()*+]|'")


def _to_python(expr: str) -> Optional[str]:
    out: List[str] = []
    for tok in _TOKEN.findall(expr.replace(" ", "")):
        if tok == "!":
            out.append(" not ")
        elif tok in ("&", "*"):
            out.append(" and ")
        elif tok in ("|", "+"):
            out.append(" or ")
        elif tok == "^":
            out.append(" != ")
        elif tok in ("(", ")"):
            out.append(tok)
        elif tok == "'":
            return None
        else:
            out.append(f"v[{tok!r}]")
    return "".join(out)


def truth_table(function: str, inputs: List[str]) -> Optional[Tuple[int, ...]]:
    """Output for every input combination (inputs[0] = LSB), or None if unparseable."""
    if not function or len(inputs) > 6:
        return None
    py = _to_python(function)
    if py is None:
        return None
    try:
        code = compile(py, "<lib-function>", "eval")
    except SyntaxError:
        return None
    rows = []
    for bits in range(1 << len(inputs)):
        v = {p: bool((bits >> k) & 1) for k, p in enumerate(inputs)}
        try:
            rows.append(1 if eval(code, {"__builtins__": {}}, {"v": v}) else 0)  # noqa: S307
        except (KeyError, NameError, TypeError):
            return None
    return tuple(rows)


def assoc_op(cell: Dict[str, Any]) -> Optional[str]:
    """'and' / 'or' / 'xor' when the single output is that op over all inputs, else None."""
    ins = signal_inputs(cell)
    outs = signal_outputs(cell)
    if len(outs) != 1 or len(ins) < 2 or cell.get("is_sequential"):
        return None
    fn = (cell.get("pins") or {}).get(outs[0], {}).get("function")
    tt = truth_table(str(fn or ""), ins)
    if tt is None:
        return None
    n = len(ins)
    full = (1 << n) - 1
    if all(tt[b] == (1 if b == full else 0) for b in range(1 << n)):
        return "and"
    if all(tt[b] == (0 if b == 0 else 1) for b in range(1 << n)):
        return "or"
    if all(tt[b] == bin(b).count("1") % 2 for b in range(1 << n)):
        return "xor"
    return None


def is_buffer(cell: Dict[str, Any]) -> bool:
    ins, outs = signal_inputs(cell), signal_outputs(cell)
    if len(ins) != 1 or len(outs) != 1 or cell.get("is_sequential"):
        return False
    fn = str((cell.get("pins") or {}).get(outs[0], {}).get("function") or "")
    return fn.replace("(", "").replace(")", "").strip() == ins[0]


def is_inverter(cell: Dict[str, Any]) -> bool:
    ins, outs = signal_inputs(cell), signal_outputs(cell)
    if len(ins) != 1 or len(outs) != 1 or cell.get("is_sequential"):
        return False
    fn = str((cell.get("pins") or {}).get(outs[0], {}).get("function") or "")
    return fn.replace("(", "").replace(")", "").replace(" ", "") == f"!{ins[0]}"


class CellLib:
    """Cached library queries over ``design.library``."""

    def __init__(self, library: Dict[str, Any]) -> None:
        self.library = library
        self.cells: Dict[str, Any] = library.get("cells", {}) or {}
        corners = library.get("corners") or {}
        self.ss: Dict[str, Any] = corners.get("ss") or self.cells
        self.ff: Dict[str, Any] = corners.get("ff") or self.cells
        self.defaults: Dict[str, Any] = library.get("defaults") or {"max_transition": 1.5}
        self._families: Dict[str, List[str]] = {}
        for name, cell in self.cells.items():
            if cell.get("stub") or cell.get("dont_use"):
                continue
            if not signal_outputs(cell):
                continue
            if name not in self.ss:
                continue
            self._families.setdefault(family_of(name), []).append(name)
        for fam in self._families.values():
            fam.sort(key=lambda n: (drive_of(n), float(self.cells[n].get("width", 0.0))))

    # ---------------------------------------------------------------- sizing
    def variants(self, cell_type: str) -> List[str]:
        """Same function, same pins, other drive strengths (weakest first)."""
        fam = self._families.get(family_of(cell_type), [])
        if cell_type not in fam:
            return [cell_type]
        pins = self._pinset(cell_type)
        return [n for n in fam if self._pinset(n) == pins]

    @lru_cache(maxsize=None)
    def _pinset(self, name: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        c = self.cells.get(name, {})
        return tuple(sorted(signal_inputs(c))), tuple(sorted(signal_outputs(c)))

    # ------------------------------------------------------------- inserted
    def buffers(self) -> List[str]:
        """Plain buffers (``buf`` family) for repair, weakest first."""
        out = [n for n in self._families.get(family_of("sky130_fd_sc_hd__buf_1"), []) if is_buffer(self.cells[n])]
        if not out:
            out = sorted(
                (n for n, c in self.cells.items() if is_buffer(c) and "clk" not in n and "dly" not in n and n in self.ss),
                key=drive_of,
            )
        return out

    def inverters(self) -> List[str]:
        return [n for n in self._families.get(family_of("sky130_fd_sc_hd__inv_1"), []) if is_inverter(self.cells[n])]

    def delay_cells(self) -> List[str]:
        """Buffers usable for hold fixing (delay cells first, then small buffers)."""
        out = [n for n, c in self.cells.items() if "dly" in n and is_buffer(c) and n in self.ss and n in self.ff]
        return out + self.buffers()[:2]

    def op_cell(self, op: str, arity: int, like: Optional[str] = None) -> Optional[str]:
        """A cell computing ``op`` over ``arity`` inputs, preferring ``like``'s drive."""
        best: Optional[Tuple[Tuple[int, int], str]] = None
        want = drive_of(like) if like else 1
        for name in self.cells:
            c = self.cells[name]
            if c.get("stub") or c.get("dont_use") or name not in self.ss:
                continue
            if len(signal_inputs(c)) != arity or self.assoc(name) != op:
                continue
            key = (abs(drive_of(name) - want), drive_of(name))
            if best is None or key < best[0]:
                best = (key, name)
        return best[1] if best else None

    @lru_cache(maxsize=None)
    def assoc(self, name: str) -> Optional[str]:
        c = self.cells.get(name)
        return assoc_op(c) if c else None

    # ---------------------------------------------------------------- limits
    def max_transition(self, cell_type: str, pin: str) -> float:
        v = (self.ss.get(cell_type, {}).get("pins", {}).get(pin, {}) or {}).get("max_transition")
        if v is None:
            v = (self.cells.get(cell_type, {}).get("pins", {}).get(pin, {}) or {}).get("max_transition")
        return float(v if v is not None else self.defaults.get("max_transition") or 1.5)

    def max_capacitance(self, cell_type: str, pin: str) -> Optional[float]:
        v = (self.ss.get(cell_type, {}).get("pins", {}).get(pin, {}) or {}).get("max_capacitance")
        if v is None:
            v = self.defaults.get("max_capacitance")
        return None if v is None else float(v)

    def width(self, cell_type: str) -> float:
        return float(self.cells.get(cell_type, {}).get("width", 1.38))

    def input_cap(self, cell_type: str, pin: str) -> float:
        return float(self.cells.get(cell_type, {}).get("pins", {}).get(pin, {}).get("capacitance", 0.002) or 0.002)


def pairs(it):
    a, b = itertools.tee(it)
    next(b, None)
    return zip(a, b)
