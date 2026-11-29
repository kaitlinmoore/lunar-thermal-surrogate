"""How quickly horizons, forcing and temperatures stop resembling each other with distance.

    uv run python scripts/horizon_similarity.py points     # draw the study's points
    uv run python scripts/horizon_similarity.py horizons   # compute (or load) every horizon
    uv run python scripts/horizon_similarity.py forcing [--workers N]   # forcing and solves
    uv run python scripts/horizon_similarity.py analyse    # pair table, summary, figures
    uv run python scripts/horizon_similarity.py summarise  # summary, figures from pairs.csv
    uv run python scripts/horizon_similarity.py area       # area left near the south pole
    uv run python scripts/horizon_similarity.py all [--workers N]

The study measures similarity between ordinary points, never at or around a
held-out site. In each band of the sampler's table (`BANDS_V2`), about 30
anchor points, each with one partner at each of 1, 2, 5, 10, 20, 35, 50, 75,
100, 150 and 200 km on a random bearing, all at least 50 km from every site and
off the 5 m site tiles (`lunar_thermal.sample_sites.sample_similarity_pairs`).
Background: anchor pairs of the same band more than 500 km apart.

Per point:

- the horizon from the engine (`lss.horizon.cached_horizon`) over the training
  terrain (`lunar_thermal.forcing.TERRAIN_LAYERS`: the 10 m south polar near
  field where it holds the 5 km cap), observer height 0.1 m, default horizon
  settings;
- forcing from `compute_forcing` (A0 = 0.12, the point's own facet) for one
  window: per band one instant is drawn from the seed, and each anchor's
  window starts at the first local midnight at the anchor at or after it. An
  anchor's partners use the anchor's window, so both points of a pair see the
  same Sun at the same clock times; a background pair (A, B) uses A's window
  for both;
- surface temperature from `solve_periodic` at the solver's default grid, with
  H = 0.068 m.

Per pair, three measures of dissimilarity (0 for identical points):

- horizon: the RMS difference of horizon elevation over azimuth (0.1 deg
  steps), deg, and 1 - r, r the correlation of the two profiles;
- forcing: the RMS difference of the absorbed-flux series divided by the
  pair's mean flux, and the absolute difference in sunlit fraction (the share
  of samples with absorbed flux > 0);
- temperature: the RMS and the maximum absolute difference of surface
  temperature over the window, K.

The forcing and temperature measures compare the two points at the same local
time: the second point's series is re-started at its own local midnight
(rolled by the hour-angle difference, treating the window as periodic, as the
solver does). Training windows start at each point's own local midnight, so
this is the comparison that matches the training data. Sunlit fraction is the
same either way (a roll doesn't change it).

Two supplementary sets, labelled, not among the study's measures:

- same clock time (suffix ``_clock``): the flux and temperature measures with
  both series as computed, over the same clock times. Two points at different
  longitudes are then at different local times;
- flat facet (suffix ``_flat``): the four forcing and temperature measures
  with both points on a flat facet (slope 0), at the same clock time, which
  isolates the horizon's effect from the point's own facet's.

For each band and measure, the median and interquartile range against
separation, the background level, and the separations at which the median
first covers 50% and 90% of the way from 0 (identical points) to the
background median, interpolated linearly in separation (from 0 at 0 km).

Outputs: the per-point and per-pair tables (CSV), the forcing arrays (npz) and
a summary (JSON) in ``$HOME/data/lunar-thermal-surrogate/derived/horizon_similarity/``
(outside the repo), and one figure per band in
``docs/figures/horizon_similarity_<band>.png``.

`summarise` rebuilds the summary and figures from the stored pair table alone
(no horizons, forcing or solves). A pair table from before same local time
became primary (with ``_lt`` columns) is rewritten in the current layout
first: its values are copied, not recomputed.

`area` prints the area left outside the exclusion circles in each 2 deg strip
from 90 to 80 S at several radii (`excluded_area`), and the points each strip
would get at the band table's provisional shares.

Written with AI assistance (Claude Code). Horizons, Sun positions and
visibility are the vendored Penumbra Luna engine's (`src/lss`, unchanged);
the forcing and solver are this repo's (`lunar_thermal.forcing`,
`lunar_thermal.solver`). Nothing is computed at a held-out site.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import socket
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from lunar_thermal.sample_sites import (
    BANDS_V2,
    DEFAULT_SEPARATIONS_M,
    SIMILARITY_FIELDS,
    SimilarityPoint,
    _rng,
    align_to_local_midnight,
    band_counts,
    excluded_area,
    great_circle_distance_m,
    held_out_sites,
    sample_similarity_pairs,
    write_similarity_points,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = (
    Path.home() / "data" / "lunar-thermal-surrogate" / "derived" / "horizon_similarity"
)
FIGURES = REPO_ROOT / "docs" / "figures"

SEED = 0
N_ANCHORS = 30
MIN_SITE_DISTANCE_M = 50_000.0
OBSERVER_HEIGHT_M = 0.1
A0 = 0.12
H_M = 0.068
BACKGROUND_MIN_M = 500_000.0
#: At most this many background pairs per band (a seeded subset of all pairs
#: more than 500 km apart), to bound the extra forcing runs.
BACKGROUND_MAX_PAIRS = 200
WINDOW_MIN = datetime(2025, 1, 1, tzinfo=UTC)
WINDOW_END = datetime(2046, 1, 1, tzinfo=UTC)

#: The six dissimilarity measures: (key, label, units).
MEASURES = (
    ("horizon_rms_deg", "Horizon RMS difference", "deg"),
    ("horizon_1_minus_r", "Horizon 1 - correlation", ""),
    ("flux_nrms", "Flux RMS difference / mean flux", ""),
    ("sunlit_diff", "Sunlit-fraction difference", ""),
    ("temp_rms_K", "Surface T RMS difference", "K"),
    ("temp_max_K", "Surface T max difference", "K"),
)

#: The comparison the primary forcing and temperature measures use.
PRIMARY_COMPARISON = (
    "same local time: the second point's series re-started at its own local "
    "midnight (rolled by the hour-angle difference), as its training windows are"
)

#: Supplementary: the forcing and temperature measures at the same clock time
#: (both series as computed), where two points at different longitudes are at
#: different local times. Sunlit fraction does not change under a roll, so it
#: is left out.
MEASURES_CLOCK = tuple(
    (f"{key}_clock", f"{label}, same clock time", unit)
    for key, label, unit in MEASURES[2:]
    if key != "sunlit_diff"
)

#: Supplementary: the forcing and temperature measures with both points on a
#: flat facet (slope 0), at the same clock time, which isolates the horizon's
#: effect from the facet's.
MEASURES_FLAT = tuple(
    (f"{key}_flat", f"{label}, flat facet", unit) for key, label, unit in MEASURES[2:]
)

ALL_MEASURES = MEASURES + MEASURES_CLOCK + MEASURES_FLAT

#: Supplementary sets as described in the summary.
SUPPLEMENTARY = {
    "_clock": "same clock time: both series as computed, over the same clock times",
    "_flat": "flat facet (slope 0) for both points, at the same clock time",
}


# --------------------------------------------------------------------------- points


def points_path(out: Path) -> Path:
    return out / "points.csv"


def cmd_points(out: Path) -> tuple[SimilarityPoint, ...]:
    """Draw the study's points and write them (CSV)."""
    t = time.perf_counter()
    pts = sample_similarity_pairs(
        BANDS_V2, N_ANCHORS, DEFAULT_SEPARATIONS_M, SEED, MIN_SITE_DISTANCE_M
    )
    write_similarity_points(pts, points_path(out))
    print(f"{len(pts)} points to {points_path(out)} ({time.perf_counter() - t:.1f} s)")
    return pts


def load_points(out: Path) -> list[dict]:
    with points_path(out).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == SIMILARITY_FIELDS
    for r in rows:
        for k in ("separation_m", "bearing_deg", "lat_deg", "lon_deg"):
            r[k] = float(r[k])
        r["nearest_site_distance_m"] = float(r["nearest_site_distance_m"])
        r["near_field"] = json.loads(r["terrain_layers"])[0]["label"]
    # Re-check what the study promises: every point >= 50 km from every site.
    sites = held_out_sites()
    lat = np.array([r["lat_deg"] for r in rows])
    lon = np.array([r["lon_deg"] for r in rows])
    slat = np.array([s.lat_deg for s in sites])
    slon = np.array([s.lon_deg for s in sites])
    d = great_circle_distance_m(lat[:, None], lon[:, None], slat, slon).min(axis=1)
    if d.min() < MIN_SITE_DISTANCE_M:
        raise RuntimeError("a study point lies within 50 km of a held-out site")
    return rows


# --------------------------------------------------------------------------- horizons


def _horizon(lat: float, lon: float):
    from lss.horizon import HorizonParams, cached_horizon
    from lunar_thermal.forcing import TERRAIN_LAYERS

    return cached_horizon(lat, lon, OBSERVER_HEIGHT_M, HorizonParams(), TERRAIN_LAYERS)


def _is_cached(lat: float, lon: float) -> bool:
    from lss.horizon import HorizonParams
    from lss.horizon.cache import cache_path, key_spec
    from lss.registry.terrain import resolve
    from lunar_thermal.forcing import TERRAIN_LAYERS

    hp = HorizonParams()
    stack = resolve(lat, lon, hp.max_range_m, TERRAIN_LAYERS)
    return cache_path(key_spec(lat, lon, OBSERVER_HEIGHT_M, hp, stack)).is_file()


def cmd_horizons(out: Path) -> dict:
    """Compute (or load from the engine's cache) every point's horizon, in this
    one process (the ray caster uses every core). Logs start and end times."""
    rows = load_points(out)
    log = {
        "host": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "load_average_at_start": os.getloadavg(),
        "start_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_points": len(rows),
    }
    print(
        f"horizons: {len(rows)} points, start {log['start_utc']}, load {log['load_average_at_start']}"
    )
    t0 = time.perf_counter()
    computed, times, missing = 0, [], {}
    for k, r in enumerate(rows):
        cached = _is_cached(r["lat_deg"], r["lon_deg"])
        t = time.perf_counter()
        h = _horizon(r["lat_deg"], r["lon_deg"])
        dt = time.perf_counter() - t
        if not cached:
            computed += 1
            times.append(dt)
        if h.missing_samples:
            missing[r["point_id"]] = int(h.missing_samples)
        if k % 50 == 0 or k == len(rows) - 1:
            el = time.perf_counter() - t0
            print(
                f"  {k + 1}/{len(rows)}  computed {computed}  {el / 60:.1f} min  "
                f"last {dt:.1f} s",
                flush=True,
            )
    log.update(
        end_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        load_average_at_end=os.getloadavg(),
        wall_s=time.perf_counter() - t0,
        computed=computed,
        mean_compute_s=float(np.mean(times)) if times else None,
        points_with_missing_samples=missing,
    )
    (out / "horizons_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps(log, indent=2))
    return log


# --------------------------------------------------------------------------- forcing


def band_instants() -> dict[str, datetime]:
    """One drawn instant per band (whole seconds, uniform over 2025-2045)."""
    span = int((WINDOW_END - WINDOW_MIN).total_seconds())
    return {
        b.name: WINDOW_MIN
        + timedelta(
            seconds=int(_rng(SEED, "similarity_window", b.name).integers(0, span))
        )
        for b in BANDS_V2
    }


def anchor_windows(rows: list[dict]) -> dict[str, datetime]:
    """Each anchor's window start: the first local midnight at the anchor at or
    after its band's instant (engine ephemeris)."""
    inst = band_instants()
    anchors = [r for r in rows if r["role"] == "anchor"]
    out = {}
    for a in anchors:
        t0 = inst[a["band"]]
        s = align_to_local_midnight(
            np.array([a["lon_deg"]]), np.zeros((1, 1), np.int64), t0
        )
        out[a["point_id"]] = t0 + timedelta(seconds=int(s[0, 0]))
    return out


def background_pairs(rows: list[dict]) -> list[tuple[str, str, float]]:
    """(A, B, distance) for anchor pairs of the same band more than 500 km
    apart: at most `BACKGROUND_MAX_PAIRS` per band, a seeded subset."""
    out = []
    for b in BANDS_V2:
        anchors = [r for r in rows if r["role"] == "anchor" and r["band"] == b.name]
        cand = []
        for i, a in enumerate(anchors):
            for c in anchors[i + 1 :]:
                d = float(
                    great_circle_distance_m(
                        a["lat_deg"], a["lon_deg"], c["lat_deg"], c["lon_deg"]
                    )
                )
                if d > BACKGROUND_MIN_M:
                    cand.append((a["point_id"], c["point_id"], d))
        if len(cand) > BACKGROUND_MAX_PAIRS:
            keep = _rng(SEED, "similarity_background", b.name).choice(
                len(cand), BACKGROUND_MAX_PAIRS, replace=False
            )
            cand = [cand[i] for i in sorted(keep)]
        out += cand
    return out


def forcing_tasks(rows: list[dict]) -> list[tuple[str, float, float, str, bool]]:
    """(point id, lat, lon, window start ISO, flat) for every forcing run
    needed: each with the point's own facet, and again on a flat facet."""
    win = anchor_windows(rows)
    by_id = {r["point_id"]: r for r in rows}
    tasks = {}
    for r in rows:
        start = win[r["anchor_id"]]
        tasks[(r["point_id"], start)] = r
    for a, b, _ in background_pairs(rows):
        tasks[(b, win[a])] = by_id[b]
    return [
        (pid, r["lat_deg"], r["lon_deg"], start.strftime("%Y-%m-%dT%H:%M:%SZ"), flat)
        for (pid, start), r in tasks.items()
        for flat in (False, True)
    ]


def task_key(point_id: str, start_iso: str, flat: bool = False) -> str:
    return f"{point_id}@{start_iso.replace(':', '')}" + ("-flat" if flat else "")


def _run_task(task: tuple[str, float, float, str, bool], out_dir: str) -> dict:
    """Forcing and periodic solve for one point and window; stores the arrays.
    With ``flat``, the facet is level (slope 0): the horizon's effect alone."""
    from lunar_thermal.forcing import HorizonGapWarning, compute_forcing
    from lunar_thermal.properties import RegolithParams
    from lunar_thermal.solver import solve_periodic

    pid, lat, lon, start_iso, flat = task
    path = Path(out_dir) / f"{task_key(pid, start_iso, flat)}.npz"
    if path.is_file():
        with np.load(path) as z:
            return json.loads(str(z["meta"]))
    start = datetime.strptime(start_iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HorizonGapWarning)
        facet = {"slope_deg": 0.0, "aspect_deg": 0.0} if flat else {}
        f = compute_forcing(lat, lon, OBSERVER_HEIGHT_M, start, a0=A0, **facet)
    t1 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = solve_periodic(f.absorbed_flux, f.dt_s, RegolithParams(H=H_M))
    t2 = time.perf_counter()
    meta = {
        "point_id": pid,
        "window_start_utc": start_iso,
        "flat_facet": flat,
        "slope_deg": f.slope_deg,
        "aspect_deg": f.aspect_deg,
        "near_field": f.terrain_layers[0]["label"],
        "horizon_missing_samples": f.horizon_missing_samples,
        "horizon_from_cache": f.horizon_from_cache,
        "converged": bool(res.converged),
        "residual_K": float(res.residual),
        "n_cycles": int(res.n_cycles),
        "forcing_s": t1 - t0,
        "solve_s": t2 - t1,
    }
    np.savez_compressed(
        path,
        flux=f.absorbed_flux.astype(np.float32),
        surface_T=res.surface_temperature.astype(np.float32),
        meta=json.dumps(meta),
    )
    return meta


def cmd_forcing(out: Path, workers: int) -> dict:
    rows = load_points(out)
    tasks = forcing_tasks(rows)
    fdir = out / "forcing"
    fdir.mkdir(parents=True, exist_ok=True)
    todo = [
        t for t in tasks if not (fdir / f"{task_key(t[0], t[3], t[4])}.npz").is_file()
    ]
    log = {
        "start_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "load_average_at_start": os.getloadavg(),
        "tasks": len(tasks),
        "to_run": len(todo),
        "workers": workers,
    }
    print(json.dumps(log))
    # One thread per worker process: the forcing and solver run serially inside.
    for k in (
        "NUMBA_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[k] = "1"
    t0 = time.perf_counter()
    metas, failed = [], {}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futs = {pool.submit(_run_task, t, str(fdir)): t for t in todo}
        for k, fut in enumerate(as_completed(futs)):
            try:
                metas.append(fut.result())
            except Exception as e:  # noqa: BLE001 (recorded per task in the log, not hidden)
                failed[futs[fut][0]] = f"{type(e).__name__}: {e}"
            if k % 100 == 0:
                print(
                    f"  {k + 1}/{len(todo)}  {(time.perf_counter() - t0) / 60:.1f} min",
                    flush=True,
                )
    log.update(
        end_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        load_average_at_end=os.getloadavg(),
        wall_s=time.perf_counter() - t0,
        failed=failed,
        sum_forcing_s=float(sum(m["forcing_s"] for m in metas)),
        sum_solve_s=float(sum(m["solve_s"] for m in metas)),
        unconverged=[m["point_id"] for m in metas if not m["converged"]],
    )
    (out / "forcing_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps({k: v for k, v in log.items() if k != "unconverged"}, indent=2))
    return log


# --------------------------------------------------------------------------- analysis


def _load_run(fdir: Path, pid: str, start: datetime, flat: bool = False) -> dict | None:
    """A stored forcing run, or None if it failed (the forcing log says why)."""
    path = fdir / f"{task_key(pid, start.strftime('%Y-%m-%dT%H:%M:%SZ'), flat)}.npz"
    if not path.is_file():
        return None
    with np.load(path) as z:
        return {
            "flux": z["flux"].astype(np.float64),
            "T": z["surface_T"].astype(np.float64),
            **json.loads(str(z["meta"])),
        }


def _forcing_measures(r1: dict, r2: dict, suffix: str = "") -> dict:
    f1, f2 = r1["flux"], r2["flux"]
    mean = 0.5 * (f1.mean() + f2.mean())
    nrms = float(np.sqrt(np.mean((f1 - f2) ** 2)) / mean) if mean > 0 else 0.0
    dT = r1["T"] - r2["T"]
    return {
        f"flux_nrms{suffix}": nrms,
        f"sunlit_diff{suffix}": float(abs((f1 > 0).mean() - (f2 > 0).mean())),
        f"temp_rms_K{suffix}": float(np.sqrt(np.mean(dT**2))),
        f"temp_max_K{suffix}": float(np.abs(dT).max()),
    }


def local_time_shift(lon1_deg: float, lon2_deg: float, n: int) -> int:
    """Samples from the start of point 1's window (at its local midnight) to
    point 2's next local midnight, at the mean rate: n samples per synodic
    month, and the hour angle at point 2 runs (lon2 - lon1) ahead of point 1's."""
    return round(n * ((lon1_deg - lon2_deg) % 360.0) / 360.0) % n


def _rolled(r: dict, shift: int) -> dict:
    """Run `r` re-started `shift` samples later, treating it as periodic, as
    the solver does (the surface temperatures are a periodic steady state)."""
    return {**r, "flux": np.roll(r["flux"], -shift), "T": np.roll(r["T"], -shift)}


def pair_measures(
    h1, h2, r1: dict, r2: dict, r1_flat: dict, r2_flat: dict, shift: int = 0
) -> dict:
    """The six dissimilarities of one pair (see the module docstring), the
    forcing and temperature ones at the same local time (point 2's series
    re-started at its own local midnight, `shift` samples on), plus two
    supplementary sets: the same at the same clock time (suffix ``_clock``),
    and with both points on a flat facet at the same clock time (``_flat``)."""
    e1, e2 = h1.elevation_deg, h2.elevation_deg
    corr = float(np.corrcoef(e1, e2)[0, 1])
    return {
        "horizon_rms_deg": float(np.sqrt(np.mean((e1 - e2) ** 2))),
        "horizon_corr": corr,
        "horizon_1_minus_r": 1.0 - corr,
        **_forcing_measures(r1, _rolled(r2, shift)),
        **_forcing_measures(r1_flat, r2_flat, "_flat"),
        **_forcing_measures(r1, r2, "_clock"),
    }


def crossing_km(
    seps_km: list[float], medians: list[float], level: float
) -> float | None:
    """First separation at which the median curve reaches `level`, linear in
    separation between the measured points and from (0, 0). None if it never
    does within the measured range."""
    pts = [(0.0, 0.0), *zip(seps_km, medians, strict=True)]
    for (x0, y0), (x1, y1) in itertools.pairwise(pts):
        if y1 >= level:
            if y0 >= level or y1 == y0:
                return x0 if y0 >= level else x1
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    return None


def cmd_analyse(out: Path) -> dict:
    rows = load_points(out)
    by_id = {r["point_id"]: r for r in rows}
    win = anchor_windows(rows)
    fdir = out / "forcing"
    horizons = {r["point_id"]: _horizon(r["lat_deg"], r["lon_deg"]) for r in rows}

    pairs, dropped = [], []
    for r in rows:
        if r["role"] != "partner":
            continue
        a = by_id[r["anchor_id"]]
        start = win[a["point_id"]]
        ra, rp = (
            _load_run(fdir, a["point_id"], start),
            _load_run(fdir, r["point_id"], start),
        )
        flat = (
            _load_run(fdir, a["point_id"], start, True),
            _load_run(fdir, r["point_id"], start, True),
        )
        if None in (ra, rp, *flat):
            dropped.append(("partner", a["point_id"], r["point_id"]))
            continue
        pairs.append(
            _pair_row("partner", a, r, r["separation_m"], start, horizons, ra, rp, flat)
        )
    for a_id, b_id, d in background_pairs(rows):
        a, b = by_id[a_id], by_id[b_id]
        start = win[a_id]
        ra, rb = _load_run(fdir, a_id, start), _load_run(fdir, b_id, start)
        flat = (_load_run(fdir, a_id, start, True), _load_run(fdir, b_id, start, True))
        if None in (ra, rb, *flat):
            dropped.append(("background", a_id, b_id))
            continue
        pairs.append(_pair_row("background", a, b, d, start, horizons, ra, rb, flat))
    write_pairs(out, pairs)
    return summarise(out, pairs, dropped)


# --------------------------------------------------------------------------- pair table

#: Columns of the pair table that are not floats.
_PAIR_STR = ("kind", "band", "anchor_id", "other_id", "window_start_utc",
             "a_near_field", "b_near_field")  # fmt: skip
_PAIR_INT = ("a_missing", "b_missing")
_PAIR_BOOL = ("a_converged", "b_converged")

#: The forcing and temperature columns that changed name when same local time
#: became the primary comparison: in the earlier layout the unsuffixed ones
#: were at the same clock time and ``_lt`` at the same local time.
_LEGACY_TIMED = ("flux_nrms", "sunlit_diff", "temp_rms_K", "temp_max_K")


def write_pairs(out: Path, rows: list[dict]) -> Path:
    path = out / "pairs.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


def _from_legacy(row: dict) -> dict:
    """A pair-table row in the earlier layout (clock time unsuffixed, local time
    ``_lt``) in the current one (local time unsuffixed, clock time ``_clock``),
    in `pair_measures`' column order. Values are moved, not recomputed."""
    new = {}
    for k, v in row.items():
        if k.endswith("_lt") or k in _LEGACY_TIMED:
            continue
        if k == "flux_nrms_flat":  # the primary set goes before the flat one
            for m in _LEGACY_TIMED:
                new[m] = row[f"{m}_lt"]
        new[k] = v
    for m in _LEGACY_TIMED:
        new[f"{m}_clock"] = row[m]
    return new


def read_pairs(out: Path) -> list[dict]:
    """The stored pair table, typed. A table in the earlier layout is
    rewritten in the current one first (values copied as stored)."""
    path = out / "pairs.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if "flux_nrms_lt" in rows[0]:
        rows = [_from_legacy(r) for r in rows]
        write_pairs(out, rows)
        print(f"rewrote {path} with same local time primary (values unchanged)")
    for r in rows:
        for k, v in r.items():
            if k in _PAIR_INT:
                r[k] = int(v)
            elif k in _PAIR_BOOL:
                if v not in ("True", "False"):
                    raise ValueError(f"{k} = {v!r} in {path}")
                r[k] = v == "True"
            elif k not in _PAIR_STR:
                r[k] = float(v)
    return rows


def cmd_summarise(out: Path) -> dict:
    """Summary and figures from the stored pair table, nothing recomputed.
    Pairs missing from it, against the pairs the study draws, are the dropped
    ones (their reasons from the forcing log)."""
    pairs = read_pairs(out)
    rows = load_points(out)
    have = {(p["kind"], p["anchor_id"], p["other_id"]) for p in pairs}
    expected = [
        ("partner", r["anchor_id"], r["point_id"])
        for r in rows
        if r["role"] == "partner"
    ] + [("background", a, b) for a, b, _ in background_pairs(rows)]
    dropped = [e for e in expected if e not in have]
    if len(expected) - len(dropped) != len(pairs):
        raise RuntimeError("the pair table holds pairs the study does not draw")
    return summarise(out, pairs, dropped)


def summarise(out: Path, pairs: list[dict], dropped: list[tuple]) -> dict:
    """Per band and measure: median and IQR against separation, background,
    s50 / s90. Writes summary.json, prints the table and draws the figures."""
    failed = json.loads((out / "forcing_log.json").read_text()).get("failed", {})
    summary = {
        "primary_comparison": PRIMARY_COMPARISON,
        "supplementary": SUPPLEMENTARY,
        "bands": {},
        "pairs_csv": str(out / "pairs.csv"),
        "pairs_dropped": [
            {"kind": k, "a": x, "b": y, "reason": failed.get(x) or failed.get(y)}
            for k, x, y in dropped
        ],
    }
    for d in summary["pairs_dropped"]:
        print(f"dropped {d['kind']} pair {d['a']} / {d['b']}: {d['reason']}")
    for band in BANDS_V2:
        bp = [p for p in pairs if p["band"] == band.name]
        if not bp:
            continue
        part = [p for p in bp if p["kind"] == "partner"]
        bg = [p for p in bp if p["kind"] == "background"]
        bsum = {
            "n_anchors": len({p["anchor_id"] for p in part}),
            "n_background_pairs": len(bg),
            "partners_outside_band": sum(
                not band.lat_min_deg <= p["b_lat_deg"] <= band.lat_max_deg for p in part
            ),
            "pairs_with_missing_horizon_samples": sum(
                p["a_missing"] > 0 or p["b_missing"] > 0 for p in bp
            ),
            "pairs_unconverged": sum(
                not (p["a_converged"] and p["b_converged"]) for p in bp
            ),
            "pairs_near_field_differs": sum(
                p["a_near_field"] != p["b_near_field"] for p in part
            ),
            "measures": {},
        }
        for key, _, _ in ALL_MEASURES:
            curve = []
            for sep in DEFAULT_SEPARATIONS_M:
                v = np.array([p[key] for p in part if p["separation_m"] == sep])
                curve.append(
                    {
                        "separation_km": sep / 1000.0,
                        "n": len(v),
                        "median": float(np.median(v)),
                        "q25": float(np.percentile(v, 25)),
                        "q75": float(np.percentile(v, 75)),
                    }
                )
            m = {"curve": curve}
            if bg:
                v = np.array([p[key] for p in bg])
                m["background"] = {
                    "n": len(v),
                    "median": float(np.median(v)),
                    "q25": float(np.percentile(v, 25)),
                    "q75": float(np.percentile(v, 75)),
                }
            bsum["measures"][key] = m
        summary["bands"][band.name] = bsum

    # Fraction-of-background separations. The 90-86 S cap is 242 km across, so
    # it has no anchor pair more than 500 km apart; it is measured against the
    # south_polar band's background instead, and labelled as such.
    for name, bsum in summary["bands"].items():
        ref = name if bsum["n_background_pairs"] else "south_polar"
        bsum["background_from"] = ref
        for key, _, _ in ALL_MEASURES:
            m = bsum["measures"][key]
            bg = summary["bands"].get(ref, {}).get("measures", {}).get(key, {})
            bgm = bg.get("background", {}).get("median")
            m["background_median_used"] = bgm
            if bgm is None:  # no background pairs at all (a partial run)
                m["s50_km"] = m["s90_km"] = m["median_at_200km_over_background"] = None
                continue
            seps = [c["separation_km"] for c in m["curve"]]
            med = [c["median"] for c in m["curve"]]
            m["s50_km"] = crossing_km(seps, med, 0.5 * bgm)
            m["s90_km"] = crossing_km(seps, med, 0.9 * bgm)
            m["median_at_200km_over_background"] = med[-1] / bgm if bgm else None
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _print_summary(summary)
    plot_figures(summary)
    return summary


def _pair_row(kind, a, b, dist, start, horizons, ra, rb, flat) -> dict:
    ha, hb = horizons[a["point_id"]], horizons[b["point_id"]]
    return {
        "kind": kind,
        "band": a["band"],
        "anchor_id": a["point_id"],
        "other_id": b["point_id"],
        "separation_m": dist,
        "a_lat_deg": a["lat_deg"],
        "a_lon_deg": a["lon_deg"],
        "b_lat_deg": b["lat_deg"],
        "b_lon_deg": b["lon_deg"],
        "window_start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "a_near_field": a["near_field"],
        "b_near_field": b["near_field"],
        "a_slope_deg": ra["slope_deg"],
        "b_slope_deg": rb["slope_deg"],
        "a_missing": int(ha.missing_samples),
        "b_missing": int(hb.missing_samples),
        "a_converged": ra["converged"],
        "b_converged": rb["converged"],
        "a_mean_flux": float(ra["flux"].mean()),
        "b_mean_flux": float(rb["flux"].mean()),
        **pair_measures(
            ha,
            hb,
            ra,
            rb,
            *flat,
            local_time_shift(a["lon_deg"], b["lon_deg"], ra["flux"].size),
        ),
    }


def _fmt_km(x):
    return "> 200" if x is None else f"{x:.1f}"


def _print_summary(summary: dict) -> None:
    for name, b in summary["bands"].items():
        print(
            f"\n{name}: anchors {b['n_anchors']}, background pairs {b['n_background_pairs']} "
            f"(background from {b['background_from']}), partners outside band "
            f"{b['partners_outside_band']}, near field differs {b['pairs_near_field_differs']}, "
            f"missing-sample pairs {b['pairs_with_missing_horizon_samples']}, "
            f"unconverged pairs {b['pairs_unconverged']}"
        )
        for key, label, unit in ALL_MEASURES:
            m = b["measures"][key]
            meds = " ".join(f"{c['median']:.3g}" for c in m["curve"])
            print(
                f"  {label:50s} s50 {_fmt_km(m['s50_km']):>6} km  s90 {_fmt_km(m['s90_km']):>6} km"
                f"  bg {m['background_median_used'] or math.nan:.3g} {unit}  medians: {meds}"
            )


def plot_figures(summary: dict) -> list[Path]:
    """One figure per band: the six measures against separation (median and
    interquartile range), with the background median and IQR and the 50% and
    90% separations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The dataviz reference palette: series slot 1 for the one measured
    # series, a neutral grey for the background reference, text inks.
    series, flat_colour, clock_colour = "#257de0", "#f47230", "#00b894"
    bg_colour = "#8a8f98"
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    paths = []
    for name, b in summary["bands"].items():
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), constrained_layout=True)
        for ax, (key, label, unit) in zip(axes.T.ravel(), MEASURES, strict=True):
            m = b["measures"][key]
            x = [c["separation_km"] for c in m["curve"]]
            lo, hi = [c["q25"] for c in m["curve"]], [c["q75"] for c in m["curve"]]
            ax.fill_between(x, lo, hi, color=series, alpha=0.18, linewidth=0)
            med = [c["median"] for c in m["curve"]]
            ax.plot(
                x, med, color=series, marker="o", ms=5, lw=2,
                label="own facet, same local time (primary)",
            )  # fmt: skip
            variants = (
                ("_clock", clock_colour, "^", "own facet, same clock time"),
                ("_flat", flat_colour, "s", "flat facet, same clock time"),
            )
            for suffix, colour, marker, vlabel in variants:
                mv = b["measures"].get(f"{key}{suffix}")
                if mv is None:
                    continue
                ax.plot(
                    x, [c["median"] for c in mv["curve"]], color=colour,
                    marker=marker, ms=4, lw=1.4, label=vlabel,
                )  # fmt: skip
                vref = (
                    summary["bands"]
                    .get(b["background_from"], {})
                    .get("measures", {})
                    .get(f"{key}{suffix}", {})
                    .get("background")
                )
                if vref is not None:
                    ax.axhline(vref["median"], color=colour, lw=0.9, ls="--", alpha=0.8)
            if key == "flux_nrms":
                handles, labels = ax.get_legend_handles_labels()
            ref = (
                summary["bands"]
                .get(b["background_from"], {})
                .get("measures", {})
                .get(key, {})
                .get("background")
            )
            if ref is not None:
                ax.axhspan(ref["q25"], ref["q75"], color=bg_colour, alpha=0.15, lw=0)
                ax.axhline(ref["median"], color=bg_colour, lw=1.2, ls="--")
                ax.annotate(
                    "background",
                    (0.98, ref["median"]),
                    xycoords=("axes fraction", "data"),
                    ha="right",
                    va="bottom",
                    fontsize=8,
                    color=ink2,
                )
            for sep, ls, lab in ((m["s50_km"], ":", "50%"), (m["s90_km"], "-.", "90%")):
                if sep is not None:
                    ax.axvline(sep, color=ink2, lw=0.9, ls=ls)
                    ax.annotate(
                        f" {lab}",
                        (sep, 0.02),
                        xycoords=("data", "axes fraction"),
                        ha="left",
                        va="bottom",
                        fontsize=7.5,
                        color=ink2,
                    )
            ax.set_xscale("log")
            ax.set_xlim(0.8, 260)
            ax.set_ylim(bottom=0)
            ax.set_title(label, fontsize=10, color=ink)
            ax.set_xlabel("separation, km", fontsize=9, color=ink2)
            if unit:
                ax.set_ylabel(unit, fontsize=9, color=ink2)
            ax.tick_params(labelsize=8, colors=ink2)
            ax.grid(True, which="major", color=grid, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        bg_note = (
            f"{b['n_background_pairs']} anchor pairs > 500 km apart"
            if b["background_from"] == name
            else "the south_polar band's (no pair here is > 500 km apart)"
        )
        fig.legend(
            handles, labels, loc="outside lower center", ncol=3, fontsize=8,
            frameon=False, labelcolor=ink2,
        )  # fmt: skip
        fig.suptitle(
            f"{name}: dissimilarity against separation, {b['n_anchors']} anchors\n"
            "blue line: median, shading: interquartile range; grey dashed line and band: "
            f"background, {bg_note};\ndotted / dash-dot: 50% / 90% of the way to it. "
            "Supplementary medians and their backgrounds (thin dashed) in colour",
            fontsize=9.5,
            color=ink,
        )
        path = FIGURES / f"horizon_similarity_{name}.png"
        fig.savefig(path, dpi=130, facecolor="white")
        plt.close(fig)
        paths.append(path)
        print(f"figure {path}")
    return paths


# --------------------------------------------------------------------------- area


STRIPS = (
    (-90.0, -88.0),
    (-88.0, -86.0),
    (-86.0, -84.0),
    (-84.0, -82.0),
    (-82.0, -80.0),
)
AREA_RADII_KM = (5, 10, 20, 25, 35, 50)


def cmd_area(out: Path, n_points: int = 6000) -> dict:
    """Area left outside the exclusion circles per 2 deg strip, 90-80 S, and
    the area-proportional points per strip at the provisional shares (each
    band's points spread over its strips in proportion to the area left)."""
    sites = held_out_sites()
    counts = band_counts(n_points, BANDS_V2)
    table = {}
    for r_km in AREA_RADII_KM:
        rows = []
        for lo, hi in STRIPS:
            band = next(
                b for b in BANDS_V2 if b.lat_min_deg <= lo and hi <= b.lat_max_deg
            )
            area, frac = excluded_area(lo, hi, r_km * 1000.0, sites)
            total = area / frac if frac else _strip_area(lo, hi)
            rows.append({"strip": f"{-hi:.0f}-{-lo:.0f} S", "band": band.name,
                         "left_km2": (total - area) / 1e6, "left_fraction": 1.0 - frac})  # fmt: skip
        for band in {r["band"] for r in rows}:
            mine = [r for r in rows if r["band"] == band]
            tot = sum(r["left_km2"] for r in mine)
            for r in mine:
                r["points"] = counts[band] * r["left_km2"] / tot if tot else 0.0
        table[r_km] = rows
    (out / "remaining_area.json").write_text(json.dumps(table, indent=2) + "\n")
    print(
        "\nArea left outside the exclusion circles, km^2 (share of strip), and points at"
    )
    print(f"the provisional shares ({n_points} points: "
          + ", ".join(f"{b} {counts[b]}" for b in ("south_near_pole", "south_polar")) + ")")  # fmt: skip
    print("strip      " + "".join(f"{r:>20} km" for r in AREA_RADII_KM))
    for i, (lo, hi) in enumerate(STRIPS):
        cells = [table[r][i] for r in AREA_RADII_KM]
        print(
            f"{cells[0]['strip']:10s} "
            + "".join(
                f"{c['left_km2']:9,.0f} ({c['left_fraction']:4.0%}) {c['points']:5.0f}"
                for c in cells
            )
        )
    return table


def _strip_area(lo: float, hi: float) -> float:
    from lunar_thermal.sample_sites import band_area_m2

    return band_area_m2(lo, hi)


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "command",
        choices=(
            "points",
            "horizons",
            "forcing",
            "analyse",
            "summarise",
            "area",
            "all",
        ),
    )
    p.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output folder (outside the repo)"
    )
    p.add_argument(
        "--workers", type=int, default=12, help="processes for the forcing stage"
    )
    a = p.parse_args(argv)
    out = a.out.resolve()
    if out.is_relative_to(REPO_ROOT):
        sys.exit(f"refusing to write data inside the repo: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if a.command in ("points", "all"):
        cmd_points(out)
    if a.command in ("horizons", "all"):
        cmd_horizons(out)
    if a.command in ("forcing", "all"):
        cmd_forcing(out, a.workers)
    if a.command in ("analyse", "all"):
        cmd_analyse(out)
    if a.command == "summarise":
        cmd_summarise(out)
    if a.command in ("area", "all"):
        cmd_area(out)


if __name__ == "__main__":
    main()
