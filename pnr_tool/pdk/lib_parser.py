"""Parse SkyWater per-cell .lib.json NLDM timing (ff corner)."""

from __future__ import annotations

from bisect import bisect_left

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _is_seq(cell_name: str, data: dict) -> bool:
    if "dfxtp" in cell_name or "dfrtp" in cell_name or "dfstp" in cell_name or "sdfxtp" in cell_name:
        return True
    for key, val in data.items():
        if key.startswith("pin,") and isinstance(val, dict):
            if str(val.get("clock", "")).lower() == "true" or val.get("clock") is True:
                return True
    return False


def _opt_float(val: Any) -> Optional[float]:
    try:
        return None if val is None else float(val)
    except (TypeError, ValueError):
        return None


def _pin_name(key: str) -> Optional[str]:
    if key.startswith("pin,"):
        return key.split(",", 1)[1]
    return None


def _extract_timing_tables(pin_data: dict) -> List[dict]:
    timing = pin_data.get("timing")
    if timing is None:
        return []
    if isinstance(timing, dict):
        return [timing]
    if isinstance(timing, list):
        return timing
    return []


def _as_float_list(val: Any) -> List[float]:
    if val is None:
        return []
    if isinstance(val, (int, float)):
        return [float(val)]
    if isinstance(val, list):
        out: List[float] = []
        for x in val:
            if isinstance(x, (list, tuple)):
                out.extend(float(y) for y in x)
            else:
                out.append(float(x))
        return out
    raise TypeError(f"expected list/number, got {type(val)}")


def _parse_nldm_table(matched: dict) -> Optional[dict]:
    """Normalize NLDM / constraint table; tolerate flat or nested values."""
    try:
        index_1 = _as_float_list(matched.get("index_1"))
        index_2 = _as_float_list(matched.get("index_2"))
    except (TypeError, ValueError):
        return None
    raw = matched.get("values", [])
    values: List[List[float]] = []
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        values = [[float(raw)]]
    elif isinstance(raw, list):
        if not raw:
            values = []
        elif isinstance(raw[0], (list, tuple)):
            try:
                values = [[float(x) for x in row] for row in raw]
            except (TypeError, ValueError):
                return None
        else:
            try:
                values = [[float(x) for x in raw]]
            except (TypeError, ValueError):
                return None
    else:
        return None
    return {"index_1": index_1, "index_2": index_2, "values": values}


def parse_lib_json_file(path: Path, cell_name: Optional[str] = None) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if cell_name is None:
        # stem: sky130_fd_sc_hd__inv_2__ff_100C_1v95 -> sky130_fd_sc_hd__inv_2
        stem = Path(path).stem
        cell_name = re.sub(r"__ff_.*$", "", stem)
        cell_name = re.sub(r"__ss_.*$", "", cell_name)
        cell_name = re.sub(r"__tt_.*$", "", cell_name)
    return {cell_name: _parse_cell(cell_name, data)}


def _parse_cell(cell_name: str, data: dict) -> Dict[str, Any]:
    pins: Dict[str, Any] = {}
    for key, val in data.items():
        pname = _pin_name(key)
        if pname is None or not isinstance(val, dict):
            continue
        direction = str(val.get("direction", "input")).lower()
        pin_info: Dict[str, Any] = {
            "direction": direction,
            "capacitance": float(val.get("capacitance", 0.0) or 0.0),
            "is_clock": bool(val.get("clock") is True or str(val.get("clock", "")).lower() == "true"),
            "function": val.get("function"),
            "max_transition": _opt_float(val.get("max_transition")),
            "max_capacitance": _opt_float(val.get("max_capacitance")),
            "timing_arcs": [],
        }
        for t in _extract_timing_tables(val):
            arc = {
                "related_pin": t.get("related_pin"),
                "timing_type": t.get("timing_type", "combinational"),
                "timing_sense": t.get("timing_sense"),
                "when": t.get("when") or t.get("sdf_cond"),
            }
            for field in (
                "cell_rise",
                "cell_fall",
                "rise_transition",
                "fall_transition",
                "rise_constraint",
                "fall_constraint",
            ):
                # keys look like "cell_rise,del_1_7_7"
                matched = None
                for k, v in t.items():
                    if k.startswith(field):
                        matched = v
                        break
                if matched and isinstance(matched, dict):
                    parsed = _parse_nldm_table(matched)
                    if parsed is not None:
                        arc[field] = parsed
            pin_info["timing_arcs"].append(arc)
        pins[pname] = pin_info

    area = float(data.get("area", 0.0) or 0.0)
    leakage = float(data.get("cell_leakage_power", 0.0) or 0.0)
    cell: Dict[str, Any] = {
        "area": area,
        "leakage_power": leakage,
        "is_sequential": _is_seq(cell_name, data),
        "pins": pins,
    }
    if data.get("cell_footprint"):
        cell["footprint"] = str(data["cell_footprint"])
    if str(data.get("dont_use", "")).lower() == "true":
        cell["dont_use"] = True
    energy = _internal_energy_pj(data)
    if energy is not None:
        cell["internal_energy_pj"] = energy
    clk_energy = _internal_energy_pj(data, clock_pins=True)
    if clk_energy is not None:
        cell["clock_energy_pj"] = clk_energy
    ip = data.get("internal_power")
    if isinstance(ip, (int, float)):
        cell["internal_power"] = float(ip)
    ip_nw = data.get("internal_power_nw")
    if isinstance(ip_nw, (int, float)):
        cell["internal_power_nw"] = float(ip_nw)
    return cell


def parse_lib_json_dir(root: Path, corner_substr: str = "ff_100C_1v95") -> Dict[str, Any]:
    cells: Dict[str, Any] = {}
    for path in Path(root).rglob(f"*{corner_substr}.lib.json"):
        cells.update(parse_lib_json_file(path))
    return cells


# id(table) -> (table, index_1, index_2, values) as plain Python floats.
# STA calls this ~10^5-10^6 times on a few thousand distinct tables; converting
# the lists to numpy arrays on every call dominated its runtime. The table is
# kept in the entry so a recycled id() is detected.
_NLDM_CACHE: Dict[int, tuple] = {}


def _nldm_arrays(table: dict) -> tuple:
    ent = _NLDM_CACHE.get(id(table))
    if ent is not None and ent[0] is table:
        return ent
    i1 = [float(v) for v in np.asarray(table["index_1"], dtype=float).ravel()]
    i2 = [float(v) for v in np.asarray(table["index_2"], dtype=float).ravel()]
    arr = np.asarray(table["values"], dtype=float)
    vals = arr.tolist() if arr.size else []
    ent = (table, i1, i2, vals, arr.size, arr.shape)
    if len(_NLDM_CACHE) > 200_000:
        _NLDM_CACHE.clear()
    _NLDM_CACHE[id(table)] = ent
    return ent


def interpolate_nldm(table: dict, slew: float, load: float) -> float:
    """2D bilinear interpolation on NLDM table; clamp to edges.

    Pure-Python scalar arithmetic in the same order as the original numpy
    version, so results are bit-identical.
    """
    if not table or not table.get("values"):
        return 0.0
    _t, i1, i2, vals, size, shape = _nldm_arrays(table)
    if size == 0:
        return 0.0
    n1, n2 = len(i1), len(i2)
    slew = float(slew)
    load = float(load)
    if slew != slew or load != load:  # NaN: keep numpy's exact semantics
        return _interpolate_nldm_np(table, slew, load)
    lo, hi = i1[0], i1[-1]
    slew = hi if slew > hi else (lo if slew < lo else slew)
    if lo > hi:
        slew = hi
    lo, hi = i2[0], i2[-1]
    load = hi if load > hi else (lo if load < lo else load)
    if lo > hi:
        load = hi
    r = bisect_left(i1, slew) - 1
    c = bisect_left(i2, load) - 1
    if n1 > 1:
        r = 0 if r < 0 else (n1 - 2 if r > n1 - 2 else r)
    else:
        r = 0
    if n2 > 1:
        c = 0 if c < 0 else (n2 - 2 if c > n2 - 2 else c)
    else:
        c = 0
    if n1 == 1 and n2 == 1:
        return float(vals[0][0])
    if n1 == 1:
        c1 = min(c + 1, n2 - 1)
        y0, y1 = i2[c], i2[c1]
        v0, v1 = vals[0][c], vals[0][min(c + 1, shape[1] - 1)]
        t = 0.0 if y1 == y0 else (load - y0) / (y1 - y0)
        return float(v0 + t * (v1 - v0))
    if n2 == 1:
        x0, x1 = i1[r], i1[min(r + 1, n1 - 1)]
        v0, v1 = vals[r][0], vals[min(r + 1, shape[0] - 1)][0]
        t = 0.0 if x1 == x0 else (slew - x0) / (x1 - x0)
        return float(v0 + t * (v1 - v0))
    x0, x1 = i1[r], i1[r + 1]
    y0, y1 = i2[c], i2[c + 1]
    row0, row1 = vals[r], vals[r + 1]
    q11, q12 = row0[c], row0[c + 1]
    q21, q22 = row1[c], row1[c + 1]
    tx = 0.0 if x1 == x0 else (slew - x0) / (x1 - x0)
    ty = 0.0 if y1 == y0 else (load - y0) / (y1 - y0)
    return float(
        q11 * (1 - tx) * (1 - ty)
        + q21 * tx * (1 - ty)
        + q12 * (1 - tx) * ty
        + q22 * tx * ty
    )


def _interpolate_nldm_np(table: dict, slew: float, load: float) -> float:
    """Original numpy implementation (reference / NaN inputs)."""
    if not table or not table.get("values"):
        return 0.0
    i1 = np.asarray(table["index_1"], dtype=float)
    i2 = np.asarray(table["index_2"], dtype=float)
    vals = np.asarray(table["values"], dtype=float)
    if vals.size == 0:
        return 0.0
    slew = float(np.clip(slew, i1[0], i1[-1]))
    load = float(np.clip(load, i2[0], i2[-1]))
    # indices
    r = np.searchsorted(i1, slew) - 1
    c = np.searchsorted(i2, load) - 1
    r = int(np.clip(r, 0, len(i1) - 2)) if len(i1) > 1 else 0
    c = int(np.clip(c, 0, len(i2) - 2)) if len(i2) > 1 else 0
    if len(i1) == 1 and len(i2) == 1:
        return float(vals[0, 0])
    if len(i1) == 1:
        y0, y1 = i2[c], i2[min(c + 1, len(i2) - 1)]
        v0, v1 = vals[0, c], vals[0, min(c + 1, vals.shape[1] - 1)]
        t = 0.0 if y1 == y0 else (load - y0) / (y1 - y0)
        return float(v0 + t * (v1 - v0))
    if len(i2) == 1:
        x0, x1 = i1[r], i1[min(r + 1, len(i1) - 1)]
        v0, v1 = vals[r, 0], vals[min(r + 1, vals.shape[0] - 1), 0]
        t = 0.0 if x1 == x0 else (slew - x0) / (x1 - x0)
        return float(v0 + t * (v1 - v0))
    x0, x1 = i1[r], i1[r + 1]
    y0, y1 = i2[c], i2[c + 1]
    q11, q12 = vals[r, c], vals[r, c + 1]
    q21, q22 = vals[r + 1, c], vals[r + 1, c + 1]
    tx = 0.0 if x1 == x0 else (slew - x0) / (x1 - x0)
    ty = 0.0 if y1 == y0 else (load - y0) / (y1 - y0)
    return float(
        q11 * (1 - tx) * (1 - ty)
        + q21 * tx * (1 - ty)
        + q12 * (1 - tx) * ty
        + q22 * tx * ty
    )


def lookup_cell_delay(
    cell: dict,
    related_pin: str,
    out_pin: str,
    slew: float,
    load: float,
    sense: str = "rise",
) -> Tuple[float, float]:
    """Return (delay_ns, out_slew_ns) for rise or fall."""
    pin = cell.get("pins", {}).get(out_pin, {})
    delay_key = "cell_rise" if sense == "rise" else "cell_fall"
    slew_key = "rise_transition" if sense == "rise" else "fall_transition"
    best: Optional[Tuple[float, float]] = None
    for arc in pin.get("timing_arcs", []):
        if arc.get("related_pin") != related_pin:
            continue
        ttype = str(arc.get("timing_type", "combinational")).lower()
        if "constraint" in ttype or ttype.startswith("setup") or ttype.startswith("hold"):
            continue
        if any(x in ttype for x in ("recovery", "removal", "min_pulse", "preset", "clear")):
            continue
        dtable = arc.get(delay_key)
        stable = arc.get(slew_key)
        if dtable:
            delay = interpolate_nldm(dtable, slew, load)
            out_slew = interpolate_nldm(stable, slew, load) if stable else slew
            # GBA: worst when-conditioned arc (mux/scan) when SDF cond is unknown
            if best is None or delay > best[0]:
                best = (delay, out_slew)
    if best is not None:
        return best
    # Fallback constant delay
    return 0.05, max(slew, 0.01)


def lookup_setup_hold(
    cell: dict,
    data_pin: str,
    clock_pin: str,
    data_slew: float,
    clock_slew: float,
    check: str = "setup",
) -> Optional[float]:
    """Return setup/hold/recovery/removal constraint (ns) from liberty, or None."""
    pin = cell.get("pins", {}).get(data_pin, {})
    want = str(check).lower()
    best: Optional[float] = None
    for arc in pin.get("timing_arcs", []):
        if arc.get("related_pin") != clock_pin:
            continue
        ttype = str(arc.get("timing_type", "")).lower()
        if want not in ttype:
            continue
        for field in ("rise_constraint", "fall_constraint"):
            table = arc.get(field)
            if not table:
                continue
            val = interpolate_nldm(table, data_slew, clock_slew)
            if best is None or val > best:
                best = val
    return best


def async_constraint_pins(cell: dict) -> List[str]:
    """Pins with recovery/removal (or set/reset) constraint arcs."""
    out: List[str] = []
    for pname, pinfo in cell.get("pins", {}).items():
        for arc in pinfo.get("timing_arcs", []) or []:
            ttype = str(arc.get("timing_type", "")).lower()
            if "recovery" in ttype or "removal" in ttype:
                if pname not in out:
                    out.append(pname)
                break
    return out


def related_pins_for_output(cell: dict, out_pin: str) -> List[str]:
    """Liberty related_pin values for delay arcs into ``out_pin``."""
    pin = cell.get("pins", {}).get(out_pin, {})
    related: List[str] = []
    for arc in pin.get("timing_arcs", []):
        ttype = str(arc.get("timing_type", "combinational")).lower()
        if "constraint" in ttype or ttype.startswith("setup") or ttype.startswith("hold"):
            continue
        rp = arc.get("related_pin")
        if rp and rp not in related:
            related.append(str(rp))
    return related


# Nominal operating point used to collapse internal-power tables to one number.
_NOMINAL_SLEW_NS = 0.1
_NOMINAL_LOAD_PF = 0.005


def _table_point(table: Any, x: float, y: float) -> Optional[float]:
    """Value of a 1-D/2-D liberty table at the index entries nearest (x, y)."""
    if not isinstance(table, dict):
        return None
    vals = table.get("values")
    if vals is None:
        return None
    try:
        i1 = [float(v) for v in (table.get("index_1") or [])]
        i2 = [float(v) for v in (table.get("index_2") or [])]
    except (TypeError, ValueError):
        return None

    def nearest(idx: List[float], v: float) -> int:
        return min(range(len(idx)), key=lambda k: abs(idx[k] - v)) if idx else 0

    try:
        if isinstance(vals, (int, float)):
            return float(vals)
        if vals and isinstance(vals[0], (list, tuple)):
            return float(vals[nearest(i1, x)][nearest(i2, y)])
        return float(vals[nearest(i1, x)])
    except (IndexError, TypeError, ValueError):
        return None


def _internal_energy_pj(data: dict, clock_pins: bool = False) -> Optional[float]:
    """Internal energy per output transition (pJ), averaged over arcs and rise/fall.

    Liberty ``internal_power`` groups on output pins hold energy tables indexed
    by input slew and output load. The value at a nominal slew/load, averaged
    over related pins and rise/fall, is what a static current model needs.
    """
    samples: List[float] = []
    for key, val in data.items():
        if _pin_name(key) is None or not isinstance(val, dict):
            continue
        is_clk = val.get("clock") is True or str(val.get("clock", "")).lower() == "true"
        if clock_pins:
            if not is_clk:
                continue
        elif str(val.get("direction", "")).lower() != "output":
            continue
        groups = val.get("internal_power")
        if isinstance(groups, dict):
            groups = [groups]
        if not isinstance(groups, list):
            continue
        for grp in groups:
            if not isinstance(grp, dict):
                continue
            per_arc = []
            for k, tbl in grp.items():
                if k.startswith("rise_power") or k.startswith("fall_power"):
                    v = _table_point(tbl, _NOMINAL_SLEW_NS, _NOMINAL_LOAD_PF)
                    if v is not None:
                        per_arc.append(v)
            if per_arc:
                samples.append(sum(per_arc) / len(per_arc))
    if not samples:
        return None
    return max(0.0, sum(samples) / len(samples))
