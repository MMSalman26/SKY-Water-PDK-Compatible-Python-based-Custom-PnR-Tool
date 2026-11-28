"""QoR regression gate: reference designs must not get worse than tests/qor/baseline.json.

Improve a metric?  Run ``python scripts/qor_baseline.py --update`` and commit the new baseline.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("qor_baseline", ROOT / "scripts" / "qor_baseline.py")
qb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qb)


@pytest.mark.parametrize("name", sorted(qb.DESIGNS))
def test_qor_not_regressed(name, pdk_cache, tmp_path):
    if not qb.available(name):
        pytest.skip(f"{name} netlist not present in this checkout")
    base = qb.load_baseline().get(name)
    if not base:
        pytest.skip(f"no baseline for {name}; run scripts/qor_baseline.py --update")
    cur = qb.measure(name, tmp_path)
    bad = qb.compare(base, cur)
    assert not bad, "QoR regressed:\n" + "\n".join(bad)


def test_compare_flags_regressions():
    base = {"drc_short": 100, "setup_wns_ps": 500.0}
    assert qb.compare(base, {"drc_short": 104, "setup_wns_ps": 480.0}) == []
    bad = qb.compare(base, {"drc_short": 200, "setup_wns_ps": 400.0})
    assert len(bad) == 2
