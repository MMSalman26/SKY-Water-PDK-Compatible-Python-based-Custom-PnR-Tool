"""Timing optimization (OpenROAD ``rsz`` / Innovus ``optDesign`` ideas).

Stages, each called from the pipeline:

* ``post_place``  : chain restructuring, max fanout / cap / slew repair,
                    setup repair (sizing + buffering), timing-driven net weights.
* ``post_cts``    : setup repair with propagated clocks, then hold repair.
* ``post_route``  : setup / hold repair on routed parasitics; changed nets are
                    re-routed by the pipeline.

Everything is generic: cell families, buffers and delay cells are discovered
from the liberty data, so any ``sky130_fd_sc_hd`` netlist works.
"""


