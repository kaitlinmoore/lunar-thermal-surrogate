"""The dataset builder's test run (500 points x 2 windows, sampler v2) and its summary.

Steps (``--step``, default ``all``):

1. **draw**: a sampler version 2 manifest with `sample_training_points`:
   500 points, 2 windows a point, seed `SEED`, the default band table
   (`BANDS_V2`, north band to 90 N), exclusion radius 50 km and the dev buffer
   at its default (the radius). `write_manifest` re-checks every point against
   the held-out sites before writing.
2. **build**: `build_dataset.build` on that manifest, the horizon stage and
   then the series stage at ``--processes``, each started only when the
   machine is quiet (busy cores from /proc/stat, as in
   ``scripts/dataset_scaling.py``). Records the UTC window, wall time and busy
   cores of each stage in ``<dataset>/testrun_timing.json``.
3. **report**: reads the dataset and writes ``<dataset>/testrun_report.json``
   and the figures ``docs/figures/dataset_testrun_*.png``: counts by band and
   split, rejections by type and band, convergence (cycles, residual, drift),
   distributions by band (slope, aspect, H, A0, mean flux, sunlit fraction,
   surface minimum, maximum and mean), slope and mean flux in 90-80 S by the
   facet's layer (10 m or 80 m) and by latitude, the temperature range within
   a window at each depth and the 1.30 m temperature, stage timings, the
   full-run estimate (6,000 points x 4 windows, horizons from this run's
   per-layer seconds and the layer mix of the sampler's seed-0 manifest,
   series from this run's rate) and the storage per sample.

Output: the manifest in ``<root>/manifest/``, the dataset in
``<root>/dataset/`` (default root
``$HOME/data/lunar-thermal-surrogate/datasets/testrun_v2_500x2``).

Usage::

    uv run python scripts/dataset_testrun.py [--step all] [--processes 24]

No held-out data: the manifest writer and the builder both refuse any point
within 50 km of a site, and nothing is computed at the sites.

Written with AI assistance (Claude Code).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from lunar_thermal import build_dataset as B
from lunar_thermal.sample_sites import (
    SAMPLER_VERSION,
    SamplingConfig,
    read_manifest,
    sample_training_points,
    write_manifest,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_scaling import busy_cores, cpu_times, utc_now, wait_for_quiet

REPO = Path(__file__).resolve().parents[1]
FIGURES = REPO / "docs" / "figures"
SEED = 20261130
N_POINTS = 500
N_WINDOWS = 2
RADIUS_M = 50_000.0
DEFAULT_ROOT = (
    Path.home() / "data" / "lunar-thermal-surrogate" / "datasets" / "testrun_v2_500x2"
)


BANDS = ("south_near_pole", "south_polar", "south_subpolar", "mid", "north_polar")
#: Fixed categorical order, one hue per band (light-surface steps).
BAND_COLOURS = dict(
    zip(BANDS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"), strict=True)
)
LAYER_COLOURS = {"10 m": "#257de0", "80 m": "#f47230", "240 m": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
FULL_POINTS = 6000
FULL_WINDOWS = 4


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def quantiles(x) -> dict:
    """min, 5%, 25%, median, 75%, 95%, max and n of a sample (empty: n only)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0}
    q = np.quantile(x, QUANTILES)
    names = ("min", "p05", "p25", "median", "p75", "p95", "max")
    return {"n": int(x.size)} | {k: float(v) for k, v in zip(names, q, strict=True)}


def circular_stats(aspect_deg) -> dict:
    """Mean direction and resultant length of aspects (0 = uniform)."""
    a = np.radians(np.asarray(aspect_deg, float))
    c, s = np.cos(a).mean(), np.sin(a).mean()
    return {
        "n": int(a.size),
        "mean_direction_deg": float(np.degrees(np.arctan2(s, c)) % 360.0),
        "resultant_length": float(np.hypot(c, s)),
    }


def layer_key(label: str) -> str:
    """Short layer name from the engine's label."""
    for key in ("10 m", "80 m", "240 m", "LDEM_128", "5 m"):
        if key in label:
            return key
    return label or "none"


def load_dataset(out: Path) -> tuple[list[dict], dict[str, np.ndarray]]:
    """All samples' metadata rows and their per-sample temperature statistics."""
    samples = read_csv(out / "samples.csv")
    by_id = {}
    depth_range = {}
    for npz in sorted(out.glob("shard_*.npz")):
        z = np.load(npz, allow_pickle=False)
        ts = z["surface_temperature"].astype(float)
        dt = z["depth_temperature"].astype(float)
        depths = [float(d) for d in z["depths_m"]]
        deep = z["depth_temperature"][:, :, -1].astype(float)
        assert abs(float(z["depths_m"][-1]) - 1.30) < 1e-9
        for i, sid in enumerate(z["sample_id"]):
            by_id[str(sid)] = (
                ts[i].min(),
                ts[i].max(),
                ts[i].mean(),
                deep[i].min(),
                deep[i].max(),
                deep[i].mean(),
            )
            depth_range[str(sid)] = dt[i].max(axis=0) - dt[i].min(axis=0)
    names = ("ts_min", "ts_max", "ts_mean", "t130_min", "t130_max", "t130_mean")
    arr = np.array([by_id[s["sample_id"]] for s in samples])
    stats = {n: arr[:, k] for k, n in enumerate(names)}
    stats["t130_range"] = stats["t130_max"] - stats["t130_min"]
    rng = np.array([depth_range[s["sample_id"]] for s in samples])
    stats["range_by_depth"] = {d: rng[:, j] for j, d in enumerate(depths)}
    return samples, stats


def col(samples, name, mask=None) -> np.ndarray:
    v = np.array([float(s[name]) for s in samples])
    return v if mask is None else v[mask]


def report(
    root: Path,
    horizons_csv: Path | None = None,
    manifest: Path | None = None,
    figures: bool = True,
) -> dict:
    """Everything the test run reports, as a dict (also written as JSON)."""
    out = root / "dataset"
    manifest = manifest or root / "manifest" / "sampling_manifest.csv"
    rows = read_csv(manifest)
    samples, T = load_dataset(out)
    rejections = read_csv(out / "rejections.csv")
    horizons = read_csv(horizons_csv or out / "horizons.csv")
    timing_path = out / "testrun_timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {}
    band = np.array([s["band"] for s in samples])
    bands = [b for b in BANDS if b in {r["band"] for r in rows}]
    n_win = len(rows[0]["window_starts_utc"].split(";"))
    rep: dict = {"manifest": str(manifest), "dataset": str(out), "windows": n_win}

    # Counts by band and split; rejections by type and band.
    pts = Counter((r["band"], r["split"]) for r in rows)
    smp = Counter((s["band"], s["split"]) for s in samples)
    rp = Counter((r["band"], r["split"]) for r in rejections)
    rep["counts"] = {
        b: {
            sp: {
                "points": pts[b, sp],
                "samples": smp[b, sp],
                "rejected_points": rp[b, sp],
            }
            for sp in ("train", "dev")
        }
        for b in bands
    }
    rep["rejections_by_type_band"] = {
        t: {
            b: sum(r["type"] == t and r["band"] == b for r in rejections) for b in bands
        }
        for t in B.REJECTION_TYPES
    }
    rep["rejections"] = [
        {
            k: r[k]
            for k in (
                "point_id",
                "band",
                "split",
                "lat_deg",
                "lon_deg",
                "type",
                "windows_rejected",
                "message",
            )
        }
        for r in rejections
    ]
    rep["horizon_status"] = dict(Counter(h["status"] for h in horizons))

    # Convergence.
    conv = np.array([s["converged"] == "true" for s in samples])
    cyc = col(samples, "n_cycles")
    res = col(samples, "residual_K")
    rep["convergence"] = {
        "unconverged": int((~conv).sum()),
        "unconverged_by_band": {b: int((~conv[band == b]).sum()) for b in bands},
        "cycles": quantiles(cyc),
        "cycles_by_band": {b: quantiles(cyc[band == b]) for b in bands},
        "residual_K": quantiles(res),
        "drift_estimate_K": quantiles(col(samples, "drift_estimate_K")),
        "extrapolations": quantiles(col(samples, "extrapolations")),
        "solver_substeps": dict(Counter(s["solver_substeps"] for s in samples)),
        "cycles_at_cap": int((cyc >= B.GROUND_TRUTH_SPINUP.max_cycles).sum()),
    }

    # Distributions by band.
    series = {
        "slope_deg": col(samples, "slope_deg"),
        "H_m": col(samples, "H_m"),
        "albedo_A0": col(samples, "albedo_A0"),
        "mean_flux_W_m2": col(samples, "mean_flux_W_m2"),
        "sunlit_fraction": col(samples, "sunlit_fraction"),
        "surface_min_K": T["ts_min"],
        "surface_max_K": T["ts_max"],
        "surface_mean_K": T["ts_mean"],
    }
    aspect = col(samples, "aspect_deg")
    rep["distributions"] = {
        name: {b: quantiles(v[band == b]) for b in bands} for name, v in series.items()
    }
    dark = series["sunlit_fraction"] == 0
    rep["dark_samples"] = {
        "by_band": {b: int((dark & (band == b)).sum()) for b in bands},
        "surface_K": quantiles(T["ts_mean"][dark]),
        "t_1_30m_K": quantiles(T["t130_mean"][dark]),
    }
    rep["distributions"]["aspect_deg"] = {
        b: circular_stats(aspect[band == b]) for b in bands
    }

    # South polar bands: slope and mean flux by facet layer, and by latitude.
    layer = np.array([layer_key(s["facet_layer"]) for s in samples])
    lat = col(samples, "lat_deg")
    south = np.isin(band, ["south_near_pole", "south_polar"])
    rep["south_polar_by_facet_layer"] = {
        lk: {
            "samples": int((south & (layer == lk)).sum()),
            "lat_range_deg": [
                float(lat[south & (layer == lk)].min()),
                float(lat[south & (layer == lk)].max()),
            ],
            "slope_deg": quantiles(series["slope_deg"][south & (layer == lk)]),
            "mean_flux_W_m2": quantiles(
                series["mean_flux_W_m2"][south & (layer == lk)]
            ),
            "baseline_ew_m": quantiles(
                col(samples, "facet_baseline_ew_m")[south & (layer == lk)]
            ),
        }
        for lk in sorted(set(layer[south]))
    }
    lat_bins = ((-90, -88), (-88, -86), (-86, -84), (-84, -82), (-82, -80))
    rep["south_polar_by_latitude"] = {
        f"{-lo}-{-hi} S": {
            lk: {
                "samples": int(m.sum()),
                "slope_median_deg": float(np.median(series["slope_deg"][m]))
                if m.any()
                else None,
                "mean_flux_median_W_m2": float(np.median(series["mean_flux_W_m2"][m]))
                if m.any()
                else None,
            }
            for lk in sorted(set(layer[south]))
            for m in [south & (layer == lk) & (lat >= lo) & (lat < hi)]
        }
        for lo, hi in lat_bins
    }

    # 1.30 m temperatures.
    rep["t_1_30m"] = {
        "range_K": quantiles(T["t130_range"]),
        "range_K_by_band": {b: quantiles(T["t130_range"][band == b]) for b in bands},
        "mean_K_by_band": {b: quantiles(T["t130_mean"][band == b]) for b in bands},
        "min_K": float(T["t130_min"].min()),
        "max_K": float(T["t130_max"].max()),
    }
    rep["range_within_window_K_by_depth"] = {
        f"{d:.2f} m": quantiles(v) for d, v in T["range_by_depth"].items()
    }

    # Timing and the updated full-run estimate.
    rep["timing"] = timing_summary(samples, horizons, timing)
    rep["estimate"] = full_run_estimate(samples, horizons, timing)

    # Storage.
    files = sorted(out.glob("shard_*"))
    npz_bytes = sum(f.stat().st_size for f in files if f.suffix == ".npz")
    all_bytes = sum(f.stat().st_size for f in files)
    n = len(samples)
    rep["storage"] = {
        "shards": len(list(out.glob("shard_*.npz"))),
        "npz_bytes": npz_bytes,
        "shard_files_bytes": all_bytes,
        "bytes_per_sample_npz": npz_bytes / n,
        "bytes_per_sample_all": all_bytes / n,
        "projected_full_run_GB": all_bytes
        / n
        * FULL_POINTS
        * FULL_WINDOWS
        * (n / (len(rows) * n_win))
        / 1e9,
        "projected_full_run_GB_no_rejections": all_bytes
        / n
        * FULL_POINTS
        * FULL_WINDOWS
        / 1e9,
    }
    (out / "testrun_report.json").write_text(
        json.dumps(rep, indent=2, default=str) + "\n"
    )
    if figures:
        plot_distributions(samples, series, aspect, band, bands)
        plot_facet_layer(lat, layer, series, south)
        plot_convergence_deep(cyc, res, conv, T, band, bands)
    return rep


def timing_summary(samples, horizons, timing) -> dict:
    hz_new = [h for h in horizons if h["from_cache"] == "false" and h["status"] == "ok"]
    by_layer = defaultdict(list)
    for h in hz_new:
        by_layer[layer_key(h["near_field"])].append(float(h["seconds"]))
    f_s, v_s = col(samples, "forcing_s"), col(samples, "solve_s")
    out = {
        "stages": timing,
        "horizon_s_by_layer": {k: quantiles(v) for k, v in sorted(by_layer.items())},
        "horizons_new": len(hz_new),
        "horizons_from_cache": sum(h["from_cache"] == "true" for h in horizons),
        "forcing_s": quantiles(f_s),
        "solve_s": quantiles(v_s),
        "sample_s_mean": float((f_s + v_s).mean()),
        "solve_ms_per_cycle_mean": 1e3 * float(np.mean(v_s / col(samples, "n_cycles"))),
        "worker_peak_rss_mb_max": float(col(samples, "worker_peak_rss_mb").max()),
        "solve_s_by_band": {
            b: float(np.mean([float(s["solve_s"]) for s in samples if s["band"] == b]))
            for b in BANDS
            if any(s["band"] == b for s in samples)
        },
    }
    if "series" in timing:
        P, wall = timing["series"]["processes"], timing["series"]["wall_s"]
        per = f_s + v_s
        out["series_samples_per_s"] = len(samples) / wall
        out["series_steady_samples_per_s"] = P / float(per.mean())
        out["series_parallel_efficiency"] = float(per.sum() / (P * wall))
    return out


def near_field_mix_v2(n_points: int = FULL_POINTS) -> Counter:
    """Near-field layer counts of the seed-0 sampler v2 manifest (resolver only)."""
    res = sample_training_points(SamplingConfig(n_points=n_points, seed=0))
    return Counter(
        layer_key(json.loads(r.terrain_layers)[0]["label"])
        if r.terrain_layers != "[]"
        else "none"
        for r in res.rows
    )


def full_run_estimate(samples, horizons, timing, n_boot: int = 2000) -> dict:
    """Device-hours for 6,000 points x 4 windows, from this run's measurements.

    Horizons: per-layer seconds of this run's new horizons, times the layer mix
    of the seed-0 v2 manifest. Series: 24,000 samples at this run's measured
    series rate (end to end, and steady state P / mean seconds per sample).
    The spread is a 5-95% bootstrap over this run's horizons and samples.
    """
    rng = np.random.default_rng(0)
    mix = near_field_mix_v2()
    by_layer = defaultdict(list)
    for h in horizons:
        if h["from_cache"] == "false" and h["status"] == "ok":
            by_layer[layer_key(h["near_field"])].append(float(h["seconds"]))
    by_layer = {k: np.array(v) for k, v in by_layer.items()}
    pooled = np.concatenate(list(by_layer.values()))
    hz = sum(c * by_layer.get(k, pooled).mean() for k, c in mix.items()) / 3600
    boot = np.zeros(n_boot)
    for k, c in mix.items():
        v = by_layer.get(k, pooled)
        boot += c * rng.choice(v, size=(n_boot, v.size)).mean(axis=1) / 3600
    n_full = FULL_POINTS * FULL_WINDOWS
    per = col(samples, "forcing_s") + col(samples, "solve_s")
    P = timing.get("series", {}).get("processes", 24)
    steady = n_full * per.mean() / P / 3600
    sb = n_full * rng.choice(per, size=(n_boot, per.size)).mean(axis=1) / P / 3600
    est = {
        "near_field_mix_v2_seed0": dict(mix),
        "horizons_h": float(hz),
        "horizons_h_p05_p95": [
            float(np.percentile(boot, 5)),
            float(np.percentile(boot, 95)),
        ],
        "series_processes": P,
        "series_steady_h": float(steady),
        "series_steady_h_p05_p95": [
            float(np.percentile(sb, 5)),
            float(np.percentile(sb, 95)),
        ],
    }
    if "series" in timing:
        est["series_end_to_end_h"] = (
            n_full / (len(samples) / timing["series"]["wall_s"]) / 3600
        )
    est["total_h"] = est["horizons_h"] + est.get("series_end_to_end_h", steady)
    return est


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=10, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _band_boxes(ax, values, band, bands):
    data = [values[band == b] for b in bands]
    bp = ax.boxplot(
        data,
        vert=False,
        widths=0.6,
        patch_artist=True,
        whis=(5, 95),
        showfliers=True,
        flierprops={"ms": 2.5, "mec": "none", "mfc": INK2, "alpha": 0.5},
        medianprops={"color": INK, "lw": 1.5},
    )
    for patch, b in zip(bp["boxes"], bands, strict=True):
        patch.set(facecolor=BAND_COLOURS[b], edgecolor="white", lw=1.0, alpha=0.9)
    for k in ("whiskers", "caps"):
        for line in bp[k]:
            line.set(color=INK2, lw=1.0)
    ax.set_yticks(
        range(1, len(bands) + 1), [f"{b} ({int((band == b).sum())})" for b in bands]
    )
    ax.invert_yaxis()


def plot_distributions(samples, series, aspect, band, bands) -> None:
    import matplotlib.pyplot as plt

    panels = [
        ("slope_deg", "Facet slope", "degrees"),
        (None, "Facet aspect (downhill azimuth)", "degrees from north"),
        ("H_m", "H", "m"),
        ("albedo_A0", "A0", ""),
        ("mean_flux_W_m2", "Mean absorbed flux", "W m$^{-2}$"),
        ("sunlit_fraction", "Sunlit fraction", "share of samples with flux > 0"),
        ("surface_min_K", "Surface minimum", "K"),
        ("surface_max_K", "Surface maximum", "K"),
        ("surface_mean_K", "Surface mean", "K"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9.5), constrained_layout=True)
    for ax, (key, title, unit) in zip(axes.flat, panels, strict=True):
        if key is None:
            edges = np.arange(0, 361, 30)
            for b in bands:
                h, _ = np.histogram(aspect[band == b], edges)
                ax.stairs(
                    h / max(h.sum(), 1), edges, color=BAND_COLOURS[b], lw=2, label=b
                )
            ax.set_xticks(range(0, 361, 90))
            _style(ax, title, unit, "share of the band's samples")
            ax.legend(fontsize=7, frameon=False, labelcolor=INK2)
        else:
            _band_boxes(ax, series[key], band, bands)
            _style(ax, title, unit)
            if ax is not axes[0, 0] and ax not in axes[:, 0]:
                ax.set_yticklabels([])
    fig.suptitle(
        "Test run, 500 points x 2 windows (sampler v2): distributions by band "
        "(boxes 25-75%, whiskers 5-95%; sample counts in brackets)",
        fontsize=11,
        color=INK,
    )
    fig.savefig(
        FIGURES / "dataset_testrun_distributions.png", dpi=120, facecolor="white"
    )
    plt.close(fig)


def plot_facet_layer(lat, layer, series, south) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, key, title, unit in (
        (axes[0], "slope_deg", "Facet slope", "degrees"),
        (axes[1], "mean_flux_W_m2", "Mean absorbed flux", "W m$^{-2}$"),
    ):
        ax.axvspan(-84, -82, color=GRID, alpha=0.7, lw=0)
        for lk in sorted(set(layer[south])):
            m = south & (layer == lk)
            ax.scatter(
                lat[m],
                series[key][m],
                s=14,
                color=LAYER_COLOURS.get(lk, INK2),
                edgecolor="white",
                lw=0.4,
                label=f"{lk} map facet ({int(m.sum())})",
            )
        _style(ax, f"{title}, 90-80 S, by the facet's layer", "latitude, degrees", unit)
        ax.legend(fontsize=8, frameon=False, labelcolor=INK2)
    axes[0].text(
        -83,
        axes[0].get_ylim()[1],
        "82-84 S",
        ha="center",
        va="top",
        fontsize=8,
        color=INK2,
    )
    fig.savefig(FIGURES / "dataset_testrun_facet_layer.png", dpi=120, facecolor="white")
    plt.close(fig)


def plot_convergence_deep(cyc, res, conv, T, band, bands) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    _band_boxes(axes[0], cyc, band, bands)
    _style(axes[0], f"Spin-up cycles ({int((~conv).sum())} unconverged)", "cycles")
    pos = res[res > 0]
    edges = (
        np.logspace(np.log10(pos.min()), np.log10(pos.max()), 30) if pos.size else 10
    )
    for b in bands:
        r = res[(band == b) & (res > 0)]
        h, e = np.histogram(r, edges)
        axes[1].stairs(h, e, color=BAND_COLOURS[b], lw=2, label=b)
    axes[1].set_xscale("log")
    _style(axes[1], "Final-cycle residual", "K", "samples")
    axes[1].legend(fontsize=7, frameon=False, labelcolor=INK2)
    # Within a window the 1.30 m temperature is constant to float32 precision
    # (its range is a few float32 steps), so the panel shows its window mean.
    _band_boxes(axes[2], T["t130_mean"], band, bands)
    _style(
        axes[2],
        "1.30 m temperature, window mean",
        f"K (range within a window \u2264 {T['t130_range'].max() * 1e3:.1f} mK)",
    )
    axes[2].set_yticklabels([])
    fig.savefig(FIGURES / "dataset_testrun_convergence.png", dpi=120, facecolor="white")
    plt.close(fig)


def log(s: str) -> None:
    print(s, flush=True)


def draw(root: Path) -> Path:
    """Draw and write the manifest (once); returns its path."""
    manifest = root / "manifest" / "sampling_manifest.csv"
    if manifest.is_file():
        log(f"draw: {manifest} exists")
        return manifest
    config = SamplingConfig(
        n_points=N_POINTS, seed=SEED, n_windows=N_WINDOWS, exclusion_radius_m=RADIUS_M
    )
    t0 = time.perf_counter()
    res = sample_training_points(config)
    write_manifest(res.rows, manifest, config)
    log(
        f"draw: {len(res.rows)} points (sampler {SAMPLER_VERSION}) in "
        f"{time.perf_counter() - t0:.0f} s -> {manifest}"
    )
    return manifest


def build(root: Path, processes: int, max_busy: float) -> dict:
    """Both stages, each timed after waiting for a quiet machine."""
    manifest = root / "manifest" / "sampling_manifest.csv"
    out = root / "dataset"
    path = out / "testrun_timing.json"
    timing = json.loads(path.read_text()) if path.is_file() else {}
    for stage in ("horizons", "series"):
        if stage in timing:
            log(f"build: {stage} stage already timed")
            continue
        q = wait_for_quiet(max_busy, log)
        t0, c0, w0 = time.perf_counter(), cpu_times(), utc_now()
        B.build(manifest, out, stage, processes, log=log)
        timing[stage] = q | {
            "window_utc": [w0, utc_now()],
            "wall_s": time.perf_counter() - t0,
            "busy_cores_during": busy_cores(c0, cpu_times()),
            "processes": 1 if stage == "horizons" else processes,
            "cpu_count": os.cpu_count(),
        }
        path.write_text(json.dumps(timing, indent=2, default=str) + "\n")
        log(f"build: {stage} stage {timing[stage]}")
    return timing


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--step", choices=("draw", "build", "report", "all"), default="all")
    p.add_argument("--processes", type=int, default=24)
    p.add_argument("--max-busy", type=float, default=1.5)
    a = p.parse_args()
    if a.step in ("draw", "all"):
        draw(a.root)
        rows = read_manifest(a.root / "manifest" / "sampling_manifest.csv")
        log(f"draw: {len(rows)} rows")
    if a.step in ("build", "all"):
        build(a.root, a.processes, a.max_busy)
    if a.step in ("report", "all"):
        rep = report(a.root)
        log(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
