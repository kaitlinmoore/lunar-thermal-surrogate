"""The horizon-similarity study's pair measures and pair-table layout.

`scripts/horizon_similarity.py` compares flux and temperature at the same local
time (primary) and at the same clock time (supplementary, suffix ``_clock``).
These tests check that the primary measures are the local-time ones, and that a
pair table stored in the earlier layout (clock time unsuffixed, local time
``_lt``) is relabelled into the current one with every value copied as stored.
The fixture is synthetic: each numeric column holds its own value, so a column
moved to the wrong name shows up.
"""

import csv
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "horizon_similarity.py"
_FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "horizon_similarity_pairs_legacy.csv"
)


def _load_script():
    """Import scripts/horizon_similarity.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location("horizon_similarity", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


hs = _load_script()


class _Horizon:
    def __init__(self, elev):
        self.elevation_deg = np.asarray(elev, dtype=float)


def _run(flux, T):
    return {"flux": np.asarray(flux, dtype=float), "T": np.asarray(T, dtype=float)}


def _pair():
    """Point 2 is point 1 three samples later in its own day: identical at the
    same local time, different at the same clock time."""
    n = 12
    flux = np.clip(np.sin(2 * np.pi * (np.arange(n) - 3) / n), 0, None) * 1000.0
    T = 100.0 + 0.2 * flux
    r1 = _run(flux, T)
    r2 = _run(np.roll(flux, 3), np.roll(T, 3))
    h = _Horizon([0.0, 1.0, 2.0, 1.0])
    return h, r1, r2


def test_primary_measures_are_same_local_time():
    h, r1, r2 = _pair()
    m = hs.pair_measures(h, h, r1, r2, r1, r2, shift=3)
    for key in ("flux_nrms", "temp_rms_K", "temp_max_K"):
        assert m[key] == 0.0  # same local time: identical series
        assert m[f"{key}_clock"] > 0.0  # same clock time: a quarter-day apart
        assert m[f"{key}_flat"] == m[f"{key}_clock"]  # flat set is at clock time
    # A roll doesn't change the sunlit fraction.
    assert m["sunlit_diff"] == m["sunlit_diff_clock"] == 0.0


def test_measure_tables_match_pair_measures():
    h, r1, r2 = _pair()
    m = hs.pair_measures(h, h, r1, r2, r1, r2, shift=3)
    for key, _, _ in hs.ALL_MEASURES:
        assert key in m
    assert not any(k.endswith("_lt") for k in m)


def test_legacy_pair_table_is_relabelled_not_recomputed(tmp_path):
    shutil.copy(_FIXTURE, tmp_path / "pairs.csv")
    with _FIXTURE.open(newline="", encoding="utf-8") as f:
        old = list(csv.DictReader(f))

    rows = hs.read_pairs(tmp_path)

    timed = ("flux_nrms", "sunlit_diff", "temp_rms_K", "temp_max_K")
    for o, r in zip(old, rows, strict=True):
        for m in timed:
            assert r[m] == float(o[f"{m}_lt"])
            assert r[f"{m}_clock"] == float(o[m])
            assert r[f"{m}_flat"] == float(o[f"{m}_flat"])
        assert not any(k.endswith("_lt") for k in r)
        assert len(r) == len(o)
        for k in o:  # everything else unchanged
            if k not in timed and not k.endswith("_lt"):
                assert str(r[k]) == o[k] or r[k] == float(o[k])
    assert [r["b_converged"] for r in rows] == [True, False]
    assert [r["b_missing"] for r in rows] == [0, 2]

    # Column order: pair_measures' order (primary, flat, clock) after the
    # per-point columns.
    h, r1, r2 = _pair()
    measure_keys = list(hs.pair_measures(h, h, r1, r2, r1, r2, shift=3))
    assert list(rows[0])[-len(measure_keys) :] == measure_keys

    # The file was rewritten in the current layout; reading it again is a no-op.
    with (tmp_path / "pairs.csv").open(newline="", encoding="utf-8") as f:
        assert "flux_nrms_lt" not in next(csv.reader(f))
    assert hs.read_pairs(tmp_path) == rows
