"""Standard-cell row legalizer used by placement and post-CTS buffer insertion."""

from __future__ import annotations

import bisect
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

DieArea = Tuple[float, float, float, float]


class RowLegalizer:
    """Tracks occupied x-intervals per placement row and hands out free slots.

    Rows are anchored at ``miny + i * row_height``. ``reserve`` returns the legal
    lower-left corner closest to the requested target, never overlapping an
    interval that was previously occupied or reserved.
    """

    def __init__(
        self,
        die_area: DieArea,
        row_height: float,
        spacing: float = 0.0,
        site_width: float = 0.46,
    ) -> None:
        minx, miny, maxx, maxy = (float(v) for v in die_area)
        self.minx = minx
        self.miny = miny
        self.maxx = maxx
        self.maxy = maxy
        self.row_height = float(row_height)
        self.spacing = float(spacing)
        self.site = float(site_width) if site_width and site_width > 0 else 0.0
        self.overflow = 0  # reservations that did not fit inside the die
        self.num_rows = max(1, int(round((maxy - miny) / self.row_height)))
        self._starts: Dict[int, List[float]] = {}
        self._ends: Dict[int, List[float]] = {}
        self._tail: Dict[int, float] = {}

    @property
    def die_area(self) -> DieArea:
        return (self.minx, self.miny, self.maxx, self.maxy)

    def row_of(self, y: float) -> int:
        idx = int(round((float(y) - self.miny) / self.row_height))
        return max(0, min(self.num_rows - 1, idx))

    def row_y(self, row: int) -> float:
        return self.miny + row * self.row_height

    def orientation(self, y: float) -> str:
        """Row orientation for a legal ``y`` (N on even rows, FS on odd)."""
        return "N" if self.row_of(y) % 2 == 0 else "FS"

    def _snap_up(self, x: float) -> float:
        if self.site <= 0:
            return x
        return self.minx + math.ceil((x - self.minx) / self.site - 1e-6) * self.site

    def _snap_down(self, x: float) -> float:
        if self.site <= 0:
            return x
        return self.minx + math.floor((x - self.minx) / self.site + 1e-6) * self.site

    def _snap_near(self, x: float) -> float:
        if self.site <= 0:
            return x
        return self.minx + round((x - self.minx) / self.site) * self.site

    @classmethod
    def from_instances(
        cls,
        instances: Mapping[str, Mapping[str, Any]],
        die_area: DieArea,
        row_height: float,
        spacing: float = 0.0,
        site_width: float = 0.46,
    ) -> "RowLegalizer":
        legalizer = cls(die_area, row_height, spacing, site_width)
        for inst in instances.values():
            width = float(inst.get("width", 0.0))
            if width <= 0:
                continue
            legalizer.occupy(float(inst["x"]), float(inst["y"]), width)
        return legalizer

    def occupy(self, x: float, y: float, width: float) -> None:
        row = self.row_of(y)
        starts = self._starts.setdefault(row, [])
        ends = self._ends.setdefault(row, [])
        pos = bisect.bisect_left(starts, x)
        starts.insert(pos, x)
        ends.insert(pos, x + width)
        self._tail[row] = max(self._tail.get(row, self.minx), x + width)

    def is_free(self, x: float, y: float, width: float) -> bool:
        """True if [x, x + width) in the row at ``y`` overlaps nothing and is inside the die."""
        if x < self.minx - 1e-9 or x + width > self.maxx + 1e-9:
            return False
        row = self.row_of(y)
        starts = self._starts.get(row, [])
        ends = self._ends.get(row, [])
        pos = bisect.bisect_left(starts, x + width - 1e-9)
        for i in range(max(0, pos - 64), pos):
            if ends[i] > x + 1e-9 and starts[i] < x + width - 1e-9:
                return False
        return True

    def release(self, x: float, y: float, width: float) -> bool:
        """Free an interval previously occupied at (x, y); True if found."""
        row = self.row_of(y)
        starts = self._starts.get(row, [])
        ends = self._ends.get(row, [])
        pos = bisect.bisect_left(starts, x - 1e-6)
        while pos < len(starts) and starts[pos] <= x + 1e-6:
            if abs(ends[pos] - starts[pos] - width) < 1e-6 or abs(ends[pos] - (x + width)) < 1e-6 + self.spacing:
                del starts[pos]
                del ends[pos]
                self._tail[row] = max(ends) if ends else self.minx
                return True
            pos += 1
        return False

    def reserve(self, width: float, target_x: float, target_y: float) -> Tuple[float, float]:
        """Reserve ``width`` near (target_x, target_y); returns the legal corner."""
        width = float(width)
        target_row = self.row_of(target_y)
        best: Optional[Tuple[float, int, float]] = None
        for row in self._rows_by_distance(target_row):
            slot = self._best_slot_in_row(row, width, target_x)
            if slot is None:
                continue
            cost = abs(slot - target_x) + abs(row - target_row) * self.row_height
            if best is None or cost < best[0]:
                best = (cost, row, slot)
            # Rows further away cannot beat a candidate already closer than the
            # vertical distance alone.
            if best[0] <= abs(row - target_row) * self.row_height:
                break
        if best is None:
            row = target_row
            slot = self._append_to_row(row, width)
        else:
            _cost, row, slot = best
        self.occupy(slot, self.row_y(row), width + self.spacing)
        return slot, self.row_y(row)

    def _rows_by_distance(self, target_row: int) -> List[int]:
        order = [target_row]
        for delta in range(1, self.num_rows):
            below = target_row - delta
            above = target_row + delta
            if below >= 0:
                order.append(below)
            if above < self.num_rows:
                order.append(above)
            if below < 0 and above >= self.num_rows:
                break
        return order

    def _best_slot_in_row(self, row: int, width: float, target_x: float) -> Optional[float]:
        """Closest site-aligned x in ``row`` with ``width + spacing`` free, or None."""
        need = width + self.spacing
        target_x = min(max(target_x, self.minx), max(self.maxx - need, self.minx))
        starts = self._starts.get(row, [])
        ends = self._ends.get(row, [])
        best: Optional[float] = None
        cursor = self.minx
        for i in range(len(starts) + 1):
            gap_end = starts[i] if i < len(starts) else self.maxx
            lo = self._snap_up(cursor)
            hi = self._snap_down(gap_end - need)
            if hi >= lo - 1e-9:
                candidate = min(max(self._snap_near(target_x), lo), hi)
                if best is None or abs(candidate - target_x) < abs(best - target_x):
                    best = candidate
            if best is not None and cursor - target_x >= abs(best - target_x):
                break
            if i < len(starts):
                cursor = max(cursor, ends[i] + self.spacing)
        return best

    def _append_to_row(self, row: int, width: float) -> float:
        """No legal slot anywhere: put the cell at the row tail and record overflow.

        The die is never widened here; the overlap shows up in DRC and in
        ``overflow`` so callers can report it.
        """
        tail = self._tail.get(row, self.minx)
        slot = self._snap_up(tail + self.spacing if tail > self.minx else self.minx)
        slot = min(slot, max(self.minx, self._snap_down(self.maxx - width)))
        self.overflow += 1
        return slot
