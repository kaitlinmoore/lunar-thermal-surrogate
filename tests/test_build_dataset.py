"""Tests for lunar_thermal.build_dataset: shards, rejections, resume, reproducibility.

Most tests replace the forcing with `synthetic_forcing_fn` below, which builds
a real `Forcing` around the flat-equator flux of `tests/synthetic_forcing.py`,
so they need no kernels or maps and run in CI. Its behaviour is chosen by the
point's longitude (`KINDS`): normal, or one of the ways the real forcing can
refuse a point. The solver is the real one, on a coarse grid with few samples
so each solve takes milliseconds (`FAST`); the ground-truth settings are the
defaults and only the `data` test uses them.

Every test point is on the far side near the equator (120-170 deg E), over
1,000 km from all 23 held-out sites; the builder's own leakage check
(`sample_sites.check_rows`) runs on every manifest here.
"""

from __future__ import annotations

import csv
import json
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from synthetic_forcing import equatorial_absorbed_flux

from lss.ephem import OutOfCoverage
from lss.horizon import HorizonUnavailable
from lunar_thermal import build_dataset as B
from lunar_thermal.forcing import Facet, Forcing, HorizonGapWarning
from lunar_thermal.sample_sites import (
    SAMPLER_VERSION,
    ManifestRow,
    SamplingConfig,
    write_manifest,
)
from lunar_thermal.solver import GridSettings, SpinupSettings

#: Coarse, fast settings: 48 samples a window, a coarse grid as deep as the
#: ground truth's, one internal step per sample (about 0.05 s a solve).
FAST = B.BuildSettings(
    n_samples=48,
    grid=GridSettings(
        layers_per_skin_depth=5.0, growth=3.0, bottom_skin_depths=25.0, max_step=1e5
    ),
    spinup=SpinupSettings(tolerance=0.05, max_cycles=3000),
    points_per_shard=3,
)

#: Stand-in behaviour by longitude (rounded to 3 decimals).
KINDS = {
    131.0: "gap",  # HorizonGapWarning and a nonzero count
    132.0: "gap_silent",  # nonzero count, no warning
    133.0: "coverage",  # OutOfCoverage
    134.0: "unavailable",  # HorizonUnavailable
    135.0: "value_error",  # ValueError (facet refused)
    136.0: "gap_late",  # only windows starting in 2040 or later have a gap
}


def synthetic_forcing_fn(
    lat, lon, height_m, window_start, *, a0, n_samples, period_s, **_
) -> Forcing:
    """A `Forcing` with flat-equator flux, shifted by the window's day of year.

    Deterministic in its arguments. Raises or flags a gap as `KINDS` says.
    """
    kind = KINDS.get(round(lon, 3), "ok")
    if kind == "coverage":
        raise OutOfCoverage("window outside the test coverage")
    if kind == "unavailable":
        raise HorizonUnavailable("no terrain layer covers the test point")
    if kind == "value_error":
        raise ValueError("no slope at the test point")
    flux, dt = equatorial_absorbed_flux(n_samples, period_s)
    flux = np.roll(flux, window_start.timetuple().tm_yday % n_samples)
    flux = flux * (1.0 - a0) / 0.88 * max(np.cos(np.radians(lat)), 0.05)
    missing = 0
    if kind in ("gap", "gap_silent") or (
        kind == "gap_late" and window_start.year >= 2040
    ):
        missing = 7
    if missing and kind != "gap_silent":
        warnings.warn("test horizon has 7 missing samples", HorizonGapWarning)
    t = np.arange(n_samples) * dt
    z = np.zeros(n_samples)
    return Forcing(
        lat=lat,
        lon=lon,
        unit_height_m=height_m,
        surface_height_m=-1234.5,
        observer_height_m=-1234.5 + height_m,
        window_start=window_start,
        period_s=period_s,
        dt_s=dt,
        t_s=t,
        absorbed_flux=flux,
        sun_elevation_deg=z,
        sun_azimuth_deg=z,
        visible_fraction=z + 1.0,
        cos_incidence=z,
        albedo=z + a0,
        distance_au=z + 1.0,
        facet=Facet(2.5, 100.0, "terrain", "test map", "test", 80.0, (160.0, 160.0)),
        a0=a0,
        albedo_a=0.06,
        albedo_b=0.25,
        solar_constant=1361.0,
        terrain_layers=({"label": "test map", "file_id": "test"},),
        fidelity_tier="standard",
        fidelity_summary="test map near field",
        horizon_missing_samples=missing,
        horizon_total_samples=1000,
        horizon_from_cache=True,
    )


class CountingForcing:
    """Wraps the stand-in and counts calls (in-process builds only)."""

    def __init__(self, fail_after: int | None = None):
        self.calls = 0
        self.fail_after = fail_after
        self.__module__ = synthetic_forcing_fn.__module__
        self.__qualname__ = synthetic_forcing_fn.__qualname__

    def __call__(self, *args, **kwargs):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt  # simulates an interrupted run
        self.calls += 1
        return synthetic_forcing_fn(*args, **kwargs)


def no_horizon(row, height_m) -> dict:
    """Horizon stage stand-in: every point ok, nothing computed."""
    return {"status": "ok", "near_field": "test map", "seconds": 0.0}


def row(k: int, lon: float, split: str = "train", band: str = "mid") -> ManifestRow:
    return ManifestRow(
        point_id=f"{band}-{k:05d}",
        lat_deg=5.0 + k,
        lon_deg=lon,
        band=band,
        split=split,
        H_m=0.02 + 0.01 * k,
        albedo_A0=0.05 + 0.02 * k,
        window_starts_utc=("2030-03-01T00:00:00Z", "2041-07-15T12:00:00Z"),
        nearest_site_id="test",
        nearest_site_distance_m=1.0e6,
        exclusion_radius_m=50_000.0,
        terrain_summary="test map near field",
        terrain_layers="[]",
        seed=0,
        sampler_version=SAMPLER_VERSION,
    )


def manifest(tmp_path: Path, rows, name: str = "manifest") -> Path:
    path = tmp_path / f"{name}.csv"
    write_manifest(rows, path, SamplingConfig(n_points=len(rows)))
    return path


def ok_rows(n: int = 4) -> list[ManifestRow]:
    bands = ("mid", "north_polar")
    return [
        row(k, 150.0 + k, split="dev" if k == 1 else "train", band=bands[k % 2])
        for k in range(n)
    ]


def run(tmp_path, rows, out="ds", settings=FAST, forcing=synthetic_forcing_fn, **kw):
    m = kw.pop("manifest_path", None) or manifest(tmp_path, rows)
    return B.build(
        m,
        tmp_path / out,
        settings=settings,
        forcing_fn=forcing,
        horizon_fn=no_horizon,
        log=lambda s: None,
        **kw,
    )


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- format


def test_shard_and_metadata_round_trip(tmp_path):
    rows = ok_rows(4)
    summary = run(tmp_path, rows)
    out = tmp_path / "ds"
    # 4 points at 3 per shard: shards 0 (3 points) and 1 (1 point).
    assert sorted(p.name for p in out.glob("shard_*.npz")) == [
        "shard_00000.npz",
        "shard_00001.npz",
    ]
    assert summary["n_samples"] == 8 and summary["n_rejected_points"] == 0
    all_ids = []
    for k, n_points in ((0, 3), (1, 1)):
        arrays, samples, rejections = B.read_shard(out, k)
        n = 2 * n_points
        assert arrays["absorbed_flux"].shape == (n, 48)
        assert arrays["absorbed_flux"].dtype == np.float32
        assert arrays["surface_temperature"].shape == (n, 48)
        assert arrays["surface_temperature"].dtype == np.float32
        assert arrays["depth_temperature"].shape == (n, 48, 7)
        assert arrays["depth_temperature"].dtype == np.float32
        np.testing.assert_array_equal(arrays["depths_m"], B.OUTPUT_DEPTHS_M)
        assert arrays["t_s"].dtype == np.float64 and arrays["t_s"].shape == (48,)
        assert arrays["converged"].all()
        assert [s["sample_id"] for s in samples] == list(arrays["sample_id"])
        assert [int(s["row"]) for s in samples] == list(range(n))
        np.testing.assert_array_equal(arrays["H_m"], [float(s["H_m"]) for s in samples])
        assert rejections == []
        all_ids += [s["sample_id"] for s in samples]
    # Manifest order, windows ascending.
    assert all_ids == [f"{r.point_id}-w{w}" for r in rows for w in (0, 1)]
    # The stored flux is the forcing's, as float32; temperatures are plausible.
    arrays, samples, _ = B.read_shard(out, 0)
    f = synthetic_forcing_fn(
        rows[0].lat_deg,
        rows[0].lon_deg,
        0.1,
        datetime(2030, 3, 1, tzinfo=UTC),
        a0=rows[0].albedo_A0,
        n_samples=48,
        period_s=FAST.period_s,
    )
    np.testing.assert_array_equal(
        arrays["absorbed_flux"][0], f.absorbed_flux.astype(np.float32)
    )
    np.testing.assert_array_equal(arrays["t_s"], f.t_s)
    assert 50.0 < arrays["surface_temperature"].min() < 400.0
    assert float(samples[0]["mean_flux_W_m2"]) == pytest.approx(f.absorbed_flux.mean())
    # The combined table is the shards' tables in order; columns are the schema.
    combined = read_csv(out / "samples.csv")
    assert [s["sample_id"] for s in combined] == all_ids
    assert tuple(combined[0]) == B.SAMPLE_FIELDS
    # Counts by band and split.
    bb = summary["by_band"]
    assert bb["mid"]["samples"] == {"train": 4, "dev": 0}
    assert bb["north_polar"]["samples"] == {"train": 2, "dev": 2}
    cfg = json.loads((out / "dataset_config.json").read_text())
    assert cfg["settings"]["output_depths_m"] == list(B.OUTPUT_DEPTHS_M)
    assert cfg["manifest"]["n_samples"] == 8


def test_ground_truth_defaults():
    s = B.BuildSettings()
    assert s.grid.layers_per_skin_depth == 40.0 and s.grid.growth == 20.0
    assert s.spinup.max_cycles == 2000
    assert s.observer_height_m == 0.1 and s.n_samples == 709
    assert s.output_depths_m == (0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 1.30)


# --------------------------------------------------------------------------- rejections


def test_every_rejection_type_is_counted_and_recorded(tmp_path, monkeypatch):
    rows = [row(0, 150.0)] + [row(k, lon) for k, lon in enumerate(KINDS, start=1)]
    rows.append(row(7, 157.0))  # solver error, by H below
    rows.append(row(8, 158.0))  # ok
    bad_h = rows[7].H_m
    real_solve = B.solve_periodic

    def solve(flux, dt, params, *a, **k):
        if params.H == bad_h:
            raise RuntimeError("Newton iteration did not converge (test)")
        return real_solve(flux, dt, params, *a, **k)

    monkeypatch.setattr(B, "solve_periodic", solve)
    summary = run(tmp_path, rows)
    out = tmp_path / "ds"
    rej = read_csv(out / "rejections.csv")
    by_id = {r["point_id"]: r for r in rej}
    expected = {
        rows[1].point_id: B.REJECT_HORIZON_GAP,
        rows[2].point_id: B.REJECT_HORIZON_GAP,
        rows[3].point_id: B.REJECT_OUT_OF_COVERAGE,
        rows[4].point_id: B.REJECT_HORIZON_UNAVAILABLE,
        rows[5].point_id: B.REJECT_FORCING_VALUE_ERROR,
        rows[6].point_id: B.REJECT_HORIZON_GAP,
        rows[7].point_id: B.REJECT_SOLVER_ERROR,
    }
    assert {k: v["type"] for k, v in by_id.items()} == expected
    # Messages and counts are kept.
    assert by_id[rows[1].point_id]["horizon_missing_samples"] == "7"
    assert "missing" in by_id[rows[2].point_id]["message"]
    assert "coverage" in by_id[rows[3].point_id]["message"]
    assert "no terrain" in by_id[rows[4].point_id]["message"]
    assert "no slope" in by_id[rows[5].point_id]["message"]
    assert "Newton" in by_id[rows[7].point_id]["message"]
    assert by_id[rows[1].point_id]["windows_rejected"] == "2"
    # A point with only its second window gapped is rejected whole.
    late = by_id[rows[6].point_id]
    assert (late["window_index"], late["windows_rejected"]) == ("1", "1")
    stored = {s["point_id"] for s in read_csv(out / "samples.csv")}
    assert stored == {rows[0].point_id, rows[8].point_id}
    # Counts: manifest minus rejections, by type and band.
    assert summary["n_samples"] == 4 and summary["n_rejected_points"] == 7
    counts = summary["by_band"]["mid"]["rejected_points"]
    assert counts == {
        B.REJECT_HORIZON_GAP: 3,
        B.REJECT_OUT_OF_COVERAGE: 1,
        B.REJECT_HORIZON_UNAVAILABLE: 1,
        B.REJECT_FORCING_VALUE_ERROR: 1,
        B.REJECT_SOLVER_ERROR: 1,
    }
    # Per-shard records agree with the combined table.
    per_shard = [r for k in range(3) for r in B.read_shard(out, k)[2]]
    assert [r["point_id"] for r in per_shard] == [r["point_id"] for r in rej]


def test_unconverged_solves_are_stored_with_their_flag(tmp_path):
    settings = B.BuildSettings(
        n_samples=48,
        grid=FAST.grid,
        spinup=SpinupSettings(tolerance=1e-6, max_cycles=3),
        points_per_shard=3,
    )
    summary = run(tmp_path, ok_rows(2), settings=settings)
    arrays, samples, rejections = B.read_shard(tmp_path / "ds", 0)
    assert len(samples) == 4 and rejections == []
    assert not arrays["converged"].any()
    assert all(s["converged"] == "false" for s in samples)
    assert all(int(s["n_cycles"]) == 3 for s in samples)
    assert all(float(s["residual_K"]) > 1e-6 for s in samples)
    assert summary["n_unconverged"] == 4
    assert summary["by_band"]["mid"]["unconverged"] == 2


# --------------------------------------------------------------------------- resume


def test_resume_skips_finished_shards_and_redoes_interrupted_ones(tmp_path):
    rows = ok_rows(5)  # shards of 3 and 2 points: 6 and 4 samples
    m = manifest(tmp_path, rows)
    # Interrupted during shard 1: shard 0 (6 samples) is written, shard 1 is not.
    f = CountingForcing(fail_after=8)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, rows, forcing=f, manifest_path=m)
    out = tmp_path / "ds"
    assert (out / "shard_00000.done.json").is_file()
    assert not (out / "shard_00001.done.json").is_file()
    first = (out / "shard_00000.npz").read_bytes()
    # Resuming computes only shard 1, from its start.
    f2 = CountingForcing()
    summary = run(tmp_path, rows, forcing=f2, manifest_path=m)
    assert f2.calls == 4
    assert summary["n_samples"] == 10
    assert (out / "shard_00000.npz").read_bytes() == first
    # A finished build does nothing.
    before = {p.name: p.stat().st_mtime_ns for p in out.iterdir()}
    f3 = CountingForcing()
    assert run(tmp_path, rows, forcing=f3, manifest_path=m) == summary
    assert f3.calls == 0
    assert {p.name: p.stat().st_mtime_ns for p in out.iterdir()} == before


def test_resume_refuses_a_changed_config(tmp_path):
    rows = ok_rows(2)
    m = manifest(tmp_path, rows)
    run(tmp_path, rows, manifest_path=m)
    other = B.BuildSettings(
        n_samples=48, grid=FAST.grid, spinup=SpinupSettings(max_cycles=3001)
    )
    with pytest.raises(ValueError, match="settings.spinup.max_cycles"):
        run(tmp_path, rows, settings=other, manifest_path=m)
    # A changed manifest (same path, different content) is refused too.
    m2 = manifest(tmp_path, [*rows, row(9, 160.0)])
    assert m2 == m
    with pytest.raises(ValueError, match="manifest.sha256"):
        run(tmp_path, rows, manifest_path=m)


def test_horizon_stage_records_every_point_and_is_skipped_when_done(tmp_path):
    rows = ok_rows(3)
    m = manifest(tmp_path, rows)
    calls = []

    def hz(r, height_m):
        calls.append((r.point_id, height_m))
        if r.point_id == rows[1].point_id:
            return {"status": "gap", "missing_samples": 3, "seconds": 0.1}
        return {"status": "ok", "near_field": "test map", "seconds": 0.1}

    kw = {"settings": FAST, "forcing_fn": synthetic_forcing_fn, "log": lambda s: None}
    assert B.build(m, tmp_path / "ds", "horizons", horizon_fn=hz, **kw) is None
    assert calls == [(r.point_id, 0.1) for r in rows]
    recs = read_csv(tmp_path / "ds" / "horizons.csv")
    assert [r["point_id"] for r in recs] == [r.point_id for r in rows]
    assert [r["status"] for r in recs] == ["ok", "gap", "ok"]
    assert not list((tmp_path / "ds").glob("shard_*"))
    B.build(m, tmp_path / "ds", "horizons", horizon_fn=hz, **kw)
    assert len(calls) == 3


# --------------------------------------------------------------------------- refusals


def test_analysis_only_rows_are_refused(tmp_path):
    m = manifest(tmp_path, ok_rows(3))
    text = m.read_text()
    with m.open(newline="") as f:
        table = list(csv.reader(f))
    col = table[0].index("analysis_only")
    assert table[2][col] == "false"
    table[2][col] = "true"
    with m.open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(table)
    with pytest.raises(ValueError, match="analysis-only"):
        run(tmp_path, [], manifest_path=m)
    assert not (tmp_path / "ds").exists()
    # A split other than train and dev is refused the same way.
    m.write_text(text.replace(",dev,", ",analysis,"))
    with pytest.raises(ValueError, match="analysis-only or not in train/dev"):
        run(tmp_path, [], manifest_path=m)


def test_manifest_without_config_and_output_inside_repo_are_refused(tmp_path):
    m = manifest(tmp_path, ok_rows(1))
    with pytest.raises(ValueError, match="inside the repo"):
        B.build(m, B._REPO_ROOT / "data" / "ds", settings=FAST, log=lambda s: None)
    B.manifest_config_path(m).unlink()
    with pytest.raises(ValueError, match="config.json not found"):
        run(tmp_path, [], manifest_path=m)


def test_rows_near_a_held_out_site_are_refused(tmp_path):
    # 1 km from the registry's first site: the writer's leakage check refuses
    # it, and so does the builder's when the CSV is edited afterwards.
    from lunar_thermal.sample_sites import held_out_sites

    site = held_out_sites()[0]
    m = manifest(tmp_path, ok_rows(1))
    lines = m.read_text().splitlines()
    cells = lines[1].split(",")
    cells[1], cells[2] = repr(site.lat_deg + 0.01), repr(site.lon_deg)
    lines[1] = ",".join(cells)
    m.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="inside the 50000 m exclusion radius"):
        run(tmp_path, [], manifest_path=m)


# --------------------------------------------------------------------------- reproducibility


def _contents(out: Path):
    arrays = {}
    for p in sorted(out.glob("shard_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            arrays[p.name] = {k: z[k] for k in z.files}
    samples = [
        {k: v for k, v in s.items() if k not in B.TIMING_FIELDS}
        for s in read_csv(out / "samples.csv")
    ]
    rej = (out / "rejections.csv").read_bytes()
    return arrays, samples, rej


def _assert_same(a, b):
    (aa, sa, ra), (ab, sb, rb) = a, b
    assert aa.keys() == ab.keys()
    for name in aa:
        assert aa[name].keys() == ab[name].keys()
        for k in aa[name]:
            np.testing.assert_array_equal(aa[name][k], ab[name][k], err_msg=k)
    assert sa == sb
    assert ra == rb


def test_same_manifest_and_config_give_identical_outputs(tmp_path):
    rows = [*ok_rows(4), row(4, 131.0)]
    m = manifest(tmp_path, rows)
    run(tmp_path, rows, out="a", manifest_path=m)
    run(tmp_path, rows, out="b", manifest_path=m)
    _assert_same(_contents(tmp_path / "a"), _contents(tmp_path / "b"))


def test_process_pool_gives_the_same_outputs(tmp_path):
    rows = [*ok_rows(4), row(4, 131.0)]
    m = manifest(tmp_path, rows)
    run(tmp_path, rows, out="serial", manifest_path=m)
    run(tmp_path, rows, out="pool", manifest_path=m, processes=2)
    _assert_same(_contents(tmp_path / "serial"), _contents(tmp_path / "pool"))


def test_column_depth_check_reports_both_runs():
    flux, dt = equatorial_absorbed_flux(48)
    recs = B.column_depth_check(
        flux,
        dt,
        H_values=(0.05,),
        grid=FAST.grid,
        spinup=FAST.spinup,
        reference_max_cycles=20_000,
    )
    (r,) = recs
    assert r["doubled_bottom_m"] > 1.9 * r["bottom_m"] > 1.30
    assert r["converged"] and r["doubled_converged"]
    assert r["max_abs_diff_K"] < 0.05


# --------------------------------------------------------------------------- data


def _have_data() -> bool:
    try:
        from lss.datafiles import get

        ids = ("naif0012", "pck00010", "de421_spk", "moon_pa_de421", "moon_fk")
        ids += ("moon_assoc_me", "ldem_128_img")
        return all(get(i).path.is_file() for i in ids)
    except (KeyError, OSError, ValueError):
        return False


@pytest.mark.data
@pytest.mark.skipif(not _have_data(), reason="needs kernels and DEMs in LSS_DATA_DIR")
def test_one_real_point_end_to_end(tmp_path):
    """5 N 60 W (1,134 km from the nearest site), one window, ground-truth settings."""
    from lunar_thermal.forcing import compute_forcing
    from lunar_thermal.properties import RegolithParams
    from lunar_thermal.solver import solve_periodic

    r = row(0, -60.0)
    r = ManifestRow(
        **{**r.__dict__, "lat_deg": 5.0, "window_starts_utc": r.window_starts_utc[:1]}
    )
    m = manifest(tmp_path, [r])
    summary = B.build(m, tmp_path / "ds", "all", 1, log=lambda s: None)
    assert summary["n_samples"] == 1 and summary["n_rejected_points"] == 0
    arrays, samples, _ = B.read_shard(tmp_path / "ds", 0)
    (s,) = samples
    assert s["converged"] == "true"
    assert s["horizon_missing_samples"] == "0"
    assert "LDEM_128" in s["facet_layer"]
    assert float(s["column_bottom_m"]) > 1.7
    f = compute_forcing(
        5.0, -60.0, 0.1, datetime(2030, 3, 1, tzinfo=UTC), a0=r.albedo_A0
    )
    np.testing.assert_array_equal(
        arrays["absorbed_flux"][0], f.absorbed_flux.astype(np.float32)
    )
    assert float(s["slope_deg"]) == f.slope_deg
    res = solve_periodic(
        f.absorbed_flux,
        f.dt_s,
        RegolithParams(H=r.H_m),
        B.GROUND_TRUTH_GRID,
        B.GROUND_TRUTH_SPINUP,
        B.OUTPUT_DEPTHS_M,
    )
    np.testing.assert_array_equal(
        arrays["surface_temperature"][0], res.surface_temperature.astype(np.float32)
    )
    np.testing.assert_array_equal(
        arrays["depth_temperature"][0], res.depth_temperature.astype(np.float32)
    )
    hz = read_csv(tmp_path / "ds" / "horizons.csv")
    assert hz[0]["status"] == "ok" and "LDEM_128" in hz[0]["near_field"]
