"""Hourly instants against hourly step averages of the forcing.

The builder forces the solver with the absorbed flux at 709 instants a
lunation (`compute_forcing`'s default). An illumination event shorter than an
hour, such as a brief sunrise on a crater rim, is then either missed or
stretched to a whole step. The alternative is to sample the flux finer and
average it over each hourly step. This script measures what that would
change, at 25 points (one window each):

* 6 points at 90-86 S and 14 at 86-80 S (one area-uniform draw at least 50 km
  from every held-out site, `sample_sites`), and 5 at 5 S-5 N;
* three hourly forcings per window, from the same horizon: the 709
  **instants**, and the **10-min** and **60 s** box averages: the flux at 6 or
  60 times the hourly rate (``n_samples = 709 m``), averaged over the step
  centred on each hourly instant (trapezoid weights over the ``m + 1`` fine
  samples from ``t_k - dt / 2`` to ``t_k + dt / 2``, wrapped periodically), so
  each average has the instant's time stamp and the same total energy;
* each solved at the builder's ground-truth settings, with the point's H;
* a **reference**: the 60 s flux solved at 60 s steps itself (ground-truth
  grid), read at the hourly instants. This is what the hourly forcings stand
  in for, so each is compared with it, as well as instants with averages.

Reported per comparison, by group (deep south, south, equatorial):
surface-temperature difference (RMS, 95th percentile and maximum of its
absolute value over the window), the difference in the window's minimum
(night) and maximum (day) surface temperature, the mean-flux difference, and
the forcing's cost per sample for each option (cached horizon, measured in one
process while nothing else runs). The builder's default stays hourly instants;
this feeds a decision at review R1.

Output: ``<out>/instants_vs_averages.json`` and
``docs/figures/instants_vs_averages.png``.

Usage::

    uv run python scripts/instants_vs_averages.py \\
        [--out $HOME/data/lunar-thermal-surrogate/instants_vs_averages] [--processes 24]

No held-out data: the points come from `sample_training_points` with a 50 km
exclusion radius and pass `write_manifest`'s leakage check.

The results in ``docs/methodology.md`` were taken with sampler version 1. A
rerun draws with the current sampler (version 2: other points, windows moved
to local midnight; dev fraction 0 here, since the comparison needs no dev
split), and refuses a ``points.csv`` left by version 1.

Written with AI assistance (Claude Code).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from lunar_thermal import build_dataset as B
from lunar_thermal.forcing import DEFAULT_SAMPLES, compute_forcing
from lunar_thermal.properties import RegolithParams
from lunar_thermal.sample_sites import (
    Band,
    SamplingConfig,
    read_manifest,
    sample_training_points,
    write_manifest,
)
from lunar_thermal.solver import solve_periodic

REPO = Path(__file__).resolve().parents[1]
FIGURE = REPO / "docs" / "figures" / "instants_vs_averages.png"
SEED = 20261129
BANDS = (
    Band("deep_south", -90.0, -86.0, 0.24),
    Band("south", -86.0, -80.0, 0.56),
    Band("equatorial", -5.0, 5.0, 0.20),
)
FACTORS = {"avg10min": 6, "avg60s": 60}


def box_average(fine: np.ndarray, m: int) -> np.ndarray:
    """Hourly averages of a series sampled ``m`` times per step (``m`` even).

    Sample ``k`` of the result is the trapezoid mean of ``fine`` from
    ``(k - 1/2) dt`` to ``(k + 1/2) dt``: fine samples ``m k - m/2 .. m k +
    m/2``, the two end ones at half weight, indices wrapped (one period).
    """
    n = fine.size // m
    w = np.ones(m + 1)
    w[0] = w[-1] = 0.5
    w /= m
    offs = np.arange(-m // 2, m // 2 + 1)
    idx = (m * np.arange(n)[:, None] + offs[None, :]) % fine.size
    return fine[idx] @ w


def solve(args):
    """One ground-truth solve; returns surface temperature at the hourly instants."""
    flux, dt, H, every = args
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        r = solve_periodic(
            flux, dt, RegolithParams(H=H), B.GROUND_TRUTH_GRID, B.GROUND_TRUTH_SPINUP
        )
    return {
        "T": r.surface_temperature[::every].copy(),
        "converged": bool(r.converged),
        "cycles": int(r.n_cycles),
        "seconds": time.perf_counter() - t0,
    }


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    ad = np.abs(d)
    return {
        "rms": float(np.sqrt(np.mean(d**2))),
        "p95": float(np.percentile(ad, 95)),
        "max": float(ad.max()),
        "min_diff": float(a.min() - b.min()),
        "max_diff": float(a.max() - b.max()),
    }


def busy_cores(seconds: float = 5.0) -> float:
    def read():
        with open("/proc/stat") as f:
            v = [float(x) for x in f.readline().split()[1:]]
        return sum(v) - v[3] - v[4], sum(v)

    a = read()
    time.sleep(seconds)
    b = read()
    return (os.cpu_count() or 1) * (b[0] - a[0]) / max(b[1] - a[1], 1e-9)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out",
        type=Path,
        default=Path.home()
        / "data"
        / "lunar-thermal-surrogate"
        / "instants_vs_averages",
    )
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    p.add_argument("--max-busy", type=float, default=1.5)
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    config = SamplingConfig(
        n_points=25, seed=SEED, bands=BANDS, n_windows=1, dev_fraction=0.0
    )
    manifest = out / "points.csv"
    if not manifest.is_file():
        write_manifest(sample_training_points(config).rows, manifest, config)
    rows = read_manifest(manifest)
    print(
        f"{len(rows)} points; nearest site "
        f"{min(r.nearest_site_distance_m for r in rows) / 1e3:.1f} km",
        flush=True,
    )

    # Horizons first (every core), so the forcing timings below are for a
    # cached horizon, as in the builder's series stage.
    for r in rows:
        compute_forcing(
            r.lat_deg,
            r.lon_deg,
            B.OBSERVER_HEIGHT_M,
            r.window_start_datetimes()[0],
            a0=r.albedo_A0,
        )
    while (b := busy_cores()) > a.max_busy:
        print(f"{b:.1f} cores busy; waiting", flush=True)
        time.sleep(25)
    timing_window = [datetime.now(UTC).isoformat(timespec="seconds")]
    forcings = {}
    cost: dict[str, list[float]] = {"instant": [], **{k: [] for k in FACTORS}}
    for r in rows:
        start = r.window_start_datetimes()[0]
        f = {}
        for name, m in (("instant", 1), *FACTORS.items()):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                fc = compute_forcing(
                    r.lat_deg,
                    r.lon_deg,
                    B.OBSERVER_HEIGHT_M,
                    start,
                    a0=r.albedo_A0,
                    n_samples=DEFAULT_SAMPLES * m,
                )
                cost[name].append(time.perf_counter() - t0)
            if fc.horizon_missing_samples or caught:
                raise RuntimeError(f"{r.point_id}: horizon gap or warning {caught}")
            f[name] = fc
        forcings[r.point_id] = f
    timing_window.append(datetime.now(UTC).isoformat(timespec="seconds"))
    print("forcings done", flush=True)

    # Solves: instants and both averages at the hourly step, and the 60 s
    # flux at its own step as the reference.
    jobs, keys = [], []
    for r in rows:
        f = forcings[r.point_id]
        dt = f["instant"].dt_s
        jobs.append((f["instant"].absorbed_flux, dt, r.H_m, 1))
        keys.append((r.point_id, "instant"))
        for name, m in FACTORS.items():
            jobs.append((box_average(f[name].absorbed_flux, m), dt, r.H_m, 1))
            keys.append((r.point_id, name))
        jobs.append((f["avg60s"].absorbed_flux, f["avg60s"].dt_s, r.H_m, 60))
        keys.append((r.point_id, "reference"))
    # Spawned workers on one thread each, as in the builder's series stage.
    with (
        B._single_thread_env(),
        ProcessPoolExecutor(a.processes, mp_context=mp.get_context("spawn")) as ex,
    ):
        res = dict(zip(keys, ex.map(solve, jobs), strict=True))
    print("solves done", flush=True)

    per_point = []
    for r in rows:
        f = forcings[r.point_id]
        fluxes = {"instant": f["instant"].absorbed_flux}
        for name, m in FACTORS.items():
            fluxes[name] = box_average(f[name].absorbed_flux, m)
        T = {k: res[r.point_id, k]["T"] for k in ("instant", *FACTORS, "reference")}
        rec = {
            "point_id": r.point_id,
            "band": r.band,
            "lat_deg": r.lat_deg,
            "lon_deg": r.lon_deg,
            "window_start_utc": r.window_starts_utc[0],
            "H_m": r.H_m,
            "nearest_site_distance_km": r.nearest_site_distance_m / 1e3,
            "slope_deg": f["instant"].slope_deg,
            "facet_layer": f["instant"].facet.layer,
            "sunlit_fraction": float(np.mean(fluxes["avg60s"] > 0)),
            "mean_flux": {k: float(v.mean()) for k, v in fluxes.items()},
            "mean_flux_60s_fine": float(f["avg60s"].absorbed_flux.mean()),
            "converged": {k: res[r.point_id, k]["converged"] for k in T},
            "cycles": {k: res[r.point_id, k]["cycles"] for k in T},
            "solve_s": {k: res[r.point_id, k]["seconds"] for k in T},
            "T_min": {k: float(v.min()) for k, v in T.items()},
            "T_max": {k: float(v.max()) for k, v in T.items()},
            "vs_avg60s": {
                k: diff_stats(T[k], T["avg60s"]) for k in ("instant", "avg10min")
            },
            "vs_reference": {
                k: diff_stats(T[k], T["reference"]) for k in ("instant", *FACTORS)
            },
        }
        per_point.append(rec)

    def group_summary(recs, path):
        out = {}
        for stat in ("rms", "p95", "max", "min_diff", "max_diff"):
            vals = [path(x)[stat] for x in recs]
            ab = [abs(v) for v in vals]
            out[stat] = {"median_abs": statistics.median(ab), "max_abs": max(ab)}
        return out

    groups = {
        "deep_south (90-86 S)": [x for x in per_point if x["band"] == "deep_south"],
        "south (86-80 S)": [x for x in per_point if x["band"] == "south"],
        "equatorial": [x for x in per_point if x["band"] == "equatorial"],
    }
    summary = {}
    for g, recs in groups.items():
        lit = [x for x in recs if x["sunlit_fraction"] > 0]
        s = {"points": len(recs), "lit_points": len(lit)}
        for k in ("instant", "avg10min"):
            s[f"{k}_vs_avg60s"] = group_summary(recs, lambda x, k=k: x["vs_avg60s"][k])
        for k in ("instant", *FACTORS):
            s[f"{k}_vs_reference"] = group_summary(
                recs, lambda x, k=k: x["vs_reference"][k]
            )
        s["mean_flux_diff_instant_minus_avg60s"] = {
            "max_abs_W_m2": max(
                abs(x["mean_flux"]["instant"] - x["mean_flux"]["avg60s"]) for x in recs
            ),
            "max_abs_relative": max(
                (
                    abs(x["mean_flux"]["instant"] - x["mean_flux"]["avg60s"])
                    / x["mean_flux"]["avg60s"]
                    if x["mean_flux"]["avg60s"] > 0
                    else 0.0
                )
                for x in recs
            ),
        }
        summary[g] = s
    result = {
        "seed": SEED,
        "timing_window_utc": timing_window,
        "forcing_cost_s": {
            k: {
                "mean": statistics.fmean(v),
                "median": statistics.median(v),
                "min": min(v),
                "max": max(v),
            }
            for k, v in cost.items()
        },
        "extra_cost_per_sample_s": {
            k: statistics.fmean(cost[k]) - statistics.fmean(cost["instant"])
            for k in FACTORS
        },
        "summary": summary,
        "points": per_point,
    }
    (out / "instants_vs_averages.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("forcing_cost_s", "extra_cost_per_sample_s", "summary")
            },
            indent=1,
        ),
        flush=True,
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    order = sorted(per_point, key=lambda x: x["lat_deg"])
    xs = np.arange(len(order))
    for k, mk in (("instant", "o"), ("avg10min", "s"), ("avg60s", "^")):
        ax1.semilogy(
            xs,
            [max(x["vs_reference"][k]["max"], 1e-4) for x in order],
            mk,
            label=f"{k}: max |dT|",
            ms=5,
        )
    ax1.set_xticks(xs, [f"{x['lat_deg']:.1f}" for x in order], rotation=90, fontsize=6)
    ax1.set_xlabel("latitude of point (deg)")
    ax1.set_ylabel("surface T against reference (K)")
    ax1.set_title("Hourly forcings against the 60 s solve")
    ax1.legend(fontsize=8)
    worst = max(per_point, key=lambda x: x["vs_reference"]["instant"]["max"])
    f = forcings[worst["point_id"]]
    T = {k: res[worst["point_id"], k]["T"] for k in ("instant", "avg60s", "reference")}
    k0 = int(np.argmax(np.abs(T["instant"] - T["reference"])))
    win = slice(max(k0 - 12, 0), k0 + 13)
    hours = np.arange(f["instant"].t_s.size)[win]
    ax2.plot(hours, T["reference"][win], "k-", label="reference (60 s solve)")
    ax2.plot(hours, T["instant"][win], "o--", ms=3, label="hourly instants")
    ax2.plot(hours, T["avg60s"][win], "s:", ms=3, label="hourly 60 s average")
    ax2.set_xlabel("hour of window")
    ax2.set_ylabel("surface T (K)")
    ax2.set_title(
        f"Largest instant error: {worst['lat_deg']:.2f}, {worst['lon_deg']:.2f}"
    )
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=120)
    print(f"wrote {FIGURE}", flush=True)


if __name__ == "__main__":
    main()
