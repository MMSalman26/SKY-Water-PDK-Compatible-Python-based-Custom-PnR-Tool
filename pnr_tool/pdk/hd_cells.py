"""Drive-strength variants published in sky130_fd_sc_hd (google/skywater-pdk-libs-sky130_fd_sc_hd).

Generated from the upstream ``cells/*/*.lef`` listing. Used by ``fetch-pdk`` to
pull every drive strength of the cell families a netlist uses, so the timing
optimizer can size gates, and to pull the buffer / inverter / delay cells it
inserts. Cells not in this table are fetched as before (exact name only).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

PREFIX = "sky130_fd_sc_hd__"

# family -> drive strengths available upstream
HD_FAMILIES: Dict[str, Tuple[int, ...]] = {
    "a2111o": (1, 2, 4,),
    "a2111oi": (0, 1, 2, 4,),
    "a211o": (1, 2, 4,),
    "a211oi": (1, 2, 4,),
    "a21bo": (1, 2, 4,),
    "a21boi": (0, 1, 2, 4,),
    "a21o": (1, 2, 4,),
    "a21oi": (1, 2, 4,),
    "a221o": (1, 2, 4,),
    "a221oi": (1, 2, 4,),
    "a222oi": (1,),
    "a22o": (1, 2, 4,),
    "a22oi": (1, 2, 4,),
    "a2bb2o": (1, 2, 4,),
    "a2bb2oi": (1, 2, 4,),
    "a311o": (1, 2, 4,),
    "a311oi": (1, 2, 4,),
    "a31o": (1, 2, 4,),
    "a31oi": (1, 2, 4,),
    "a32o": (1, 2, 4,),
    "a32oi": (1, 2, 4,),
    "a41o": (1, 2, 4,),
    "a41oi": (1, 2, 4,),
    "and2": (0, 1, 2, 4,),
    "and2b": (1, 2, 4,),
    "and3": (1, 2, 4,),
    "and3b": (1, 2, 4,),
    "and4": (1, 2, 4,),
    "and4b": (1, 2, 4,),
    "and4bb": (1, 2, 4,),
    "buf": (1, 2, 4, 6, 8, 12, 16,),
    "bufbuf": (8, 16,),
    "bufinv": (8, 16,),
    "clkbuf": (1, 2, 4, 8, 16,),
    "clkdlybuf4s15": (1, 2,),
    "clkdlybuf4s18": (1, 2,),
    "clkdlybuf4s25": (1, 2,),
    "clkdlybuf4s50": (1, 2,),
    "clkinv": (1, 2, 4, 8, 16,),
    "clkinvlp": (2, 4,),
    "conb": (1,),
    "decap": (3, 4, 6, 8, 12,),
    "dfbbn": (1, 2,),
    "dfbbp": (1,),
    "dfrbp": (1, 2,),
    "dfrtn": (1,),
    "dfrtp": (1, 2, 4,),
    "dfsbp": (1, 2,),
    "dfstp": (1, 2, 4,),
    "dfxbp": (1, 2,),
    "dfxtp": (1, 2, 4,),
    "diode": (2,),
    "dlclkp": (1, 2, 4,),
    "dlrbn": (1, 2,),
    "dlrbp": (1, 2,),
    "dlrtn": (1, 2, 4,),
    "dlrtp": (1, 2, 4,),
    "dlxbn": (1, 2,),
    "dlxbp": (1,),
    "dlxtn": (1, 2, 4,),
    "dlxtp": (1,),
    "dlygate4sd1": (1,),
    "dlygate4sd2": (1,),
    "dlygate4sd3": (1,),
    "dlymetal6s2s": (1,),
    "dlymetal6s4s": (1,),
    "dlymetal6s6s": (1,),
    "ebufn": (1, 2, 4, 8,),
    "edfxbp": (1,),
    "edfxtp": (1,),
    "einvn": (0, 1, 2, 4, 8,),
    "einvp": (1, 2, 4, 8,),
    "fa": (1, 2, 4,),
    "fah": (1,),
    "fahcin": (1,),
    "fahcon": (1,),
    "fill": (1, 2, 4, 8,),
    "ha": (1, 2, 4,),
    "inv": (1, 2, 4, 6, 8, 12, 16,),
    "lpflow_bleeder": (1,),
    "lpflow_clkbufkapwr": (1, 2, 4, 8, 16,),
    "lpflow_clkinvkapwr": (1, 2, 4, 8, 16,),
    "lpflow_decapkapwr": (3, 4, 6, 8, 12,),
    "lpflow_inputiso0n": (1,),
    "lpflow_inputiso0p": (1,),
    "lpflow_inputiso1n": (1,),
    "lpflow_inputiso1p": (1,),
    "lpflow_inputisolatch": (1,),
    "lpflow_isobufsrc": (1, 2, 4, 8, 16,),
    "lpflow_isobufsrckapwr": (16,),
    "lpflow_lsbuf_lh_hl_isowell_tap": (1, 2, 4,),
    "lpflow_lsbuf_lh_isowell": (4,),
    "lpflow_lsbuf_lh_isowell_tap": (1, 2, 4,),
    "maj3": (1, 2, 4,),
    "mux2": (1, 2, 4, 8,),
    "mux2i": (1, 2, 4,),
    "mux4": (1, 2, 4,),
    "nand2": (1, 2, 4, 8,),
    "nand2b": (1, 2, 4,),
    "nand3": (1, 2, 4,),
    "nand3b": (1, 2, 4,),
    "nand4": (1, 2, 4,),
    "nand4b": (1, 2, 4,),
    "nand4bb": (1, 2, 4,),
    "nor2": (1, 2, 4, 8,),
    "nor2b": (1, 2, 4,),
    "nor3": (1, 2, 4,),
    "nor3b": (1, 2, 4,),
    "nor4": (1, 2, 4,),
    "nor4b": (1, 2, 4,),
    "nor4bb": (1, 2, 4,),
    "o2111a": (1, 2, 4,),
    "o2111ai": (1, 2, 4,),
    "o211a": (1, 2, 4,),
    "o211ai": (1, 2, 4,),
    "o21a": (1, 2, 4,),
    "o21ai": (0, 1, 2, 4,),
    "o21ba": (1, 2, 4,),
    "o21bai": (1, 2, 4,),
    "o221a": (1, 2, 4,),
    "o221ai": (1, 2, 4,),
    "o22a": (1, 2, 4,),
    "o22ai": (1, 2, 4,),
    "o2bb2a": (1, 2, 4,),
    "o2bb2ai": (1, 2, 4,),
    "o311a": (1, 2, 4,),
    "o311ai": (0, 1, 2, 4,),
    "o31a": (1, 2, 4,),
    "o31ai": (1, 2, 4,),
    "o32a": (1, 2, 4,),
    "o32ai": (1, 2, 4,),
    "o41a": (1, 2, 4,),
    "o41ai": (1, 2, 4,),
    "or2": (0, 1, 2, 4,),
    "or2b": (1, 2, 4,),
    "or3": (1, 2, 4,),
    "or3b": (1, 2, 4,),
    "or4": (1, 2, 4,),
    "or4b": (1, 2, 4,),
    "or4bb": (1, 2, 4,),
    "probe_p": (8,),
    "probec_p": (8,),
    "sdfbbn": (1, 2,),
    "sdfbbp": (1,),
    "sdfrbp": (1, 2,),
    "sdfrtn": (1,),
    "sdfrtp": (1, 2, 4,),
    "sdfsbp": (1, 2,),
    "sdfstp": (1, 2, 4,),
    "sdfxbp": (1, 2,),
    "sdfxtp": (1, 2, 4,),
    "sdlclkp": (1, 2, 4,),
    "sedfxbp": (1, 2,),
    "sedfxtp": (1, 2, 4,),
    "tap": (1, 2,),
    "tapvgnd": (1,),
    "tapvgnd2": (1,),
    "tapvpwrvgnd": (1,),
    "xnor2": (1, 2, 4,),
    "xnor3": (1, 2, 4,),
    "xor2": (1, 2, 4,),
    "xor3": (1, 2, 4,),
}

# Families the optimizer may insert into any design.
OPT_FAMILIES: Tuple[str, ...] = (
    "buf",
    "inv",
    "clkbuf",
    "dlygate4sd1",
    "dlygate4sd2",
    "dlygate4sd3",
    "dlymetal6s2s",
    "dlymetal6s4s",
    "dlymetal6s6s",
)


def split_stem(stem: str) -> Tuple[str, int] | None:
    """``sky130_fd_sc_hd__or2_2`` -> ("or2", 2); None if not a sized HD cell."""
    if not stem.startswith(PREFIX):
        return None
    base = stem[len(PREFIX):]
    head, _, tail = base.rpartition("_")
    if not head or not tail.isdigit():
        return None
    return head, int(tail)


def family_variants(stem: str) -> List[str]:
    """Every published drive strength of ``stem``'s family (including itself)."""
    parts = split_stem(stem)
    if parts is None or parts[0] not in HD_FAMILIES:
        return [stem]
    fam = parts[0]
    return [f"{PREFIX}{fam}_{d}" for d in HD_FAMILIES[fam]]


def optimizer_cells() -> List[str]:
    out: List[str] = []
    for fam in OPT_FAMILIES:
        out.extend(f"{PREFIX}{fam}_{d}" for d in HD_FAMILIES.get(fam, ()))
    return out
