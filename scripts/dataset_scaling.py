"""How fast the dataset builder runs, and how it scales across processes.

Draws a small manifest with the current sampler (48 points x 4 windows, fixed
seed, all bands, at least 50 km from every held-out site;
`sample_sites.write_manifest`), then:

1. **Horizon stage** (`build_dataset.build(..., stage="horizons")`): one
   process, the ray-casting kernel on every core. Seconds per new horizon by
   near-field layer (10 m, 80 m, 240 m, LDEM_128).
2. **Series stage** at each process count (default 1, 4, 8, 12, 24), each
   into a fresh folder, on a subset of the points (8 samples per process, at
   least 24 and at most all 192; the subset is a fixed shuffle of the
   manifest, so every subset mixes the bands). Per run: wall time, samples per
   second end to end, mean seconds per sample split into forcing and solve,
   the steady-state rate ``P / mean seconds per sample`` (what a long run
   approaches, without the start-up and the tail), and the largest worker's
   peak memory.
3. Solve time and spin-up cycles against H and band.
4. A device-hour estimate for the full run (6,000 points x 4 windows):
   horizons from the per-layer times and the layer mix of the current
   sampler's seed-0 manifest; series from the best steady-state rate, with a
   5-95% bootstrap spread over the measured samples.

Shared machine: before each timing run the script measures how busy the CPUs
are over 5 s (from /proc/stat) and waits while more than ``--max-busy`` cores
are in use by anything else. It records the busy cores before and during each
run, the load average, and the UTC time window, so a contended measurement
shows in the output.

Output: ``<out-root>/run_<UTC time>/`` holds the manifests, the datasets and
``scaling.json``; the figure goes to ``docs/figures/dataset_scaling.png``.

Usage::

    uv run python scripts/dataset_scaling.py \\
        [--out-root $HOME/data/lunar-thermal-surrogate/scaling] \\
        [--processes 1,4,8,12,24]

No held-out data: the manifest writer refuses any point within 50 km of a
site, and nothing is computed at the sites.

The results in ``docs/methodology.md`` were taken with sampler version 1
(2026-11-28, before version 2). A rerun draws with the current sampler, so
its points, windows and layer mix differ.

Written with AI assistance (Claude Code).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import statistics
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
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

REPO = Path(__file__).resolve().parents[1]
FIGURE = REPO / "docs" / "figures" / "dataset_scaling.png"
SEED = 20261128
FULL_POINTS = 6000
FULL_WINDOWS = 4


def cpu_times() -> tuple[float, float]:
    """(busy, total) jiffies summed over all CPUs, from /proc/stat."""
    with open("/proc/stat") as f:
        v = [float(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]  # idle + iowait
    return sum(v) - idle, sum(v)


def busy_cores(t0: tuple[float, float], t1: tuple[float, float]) -> float:
    """Average busy cores between two `cpu_times` readings."""
    n = os.cpu_count() or 1
    return n * (t1[0] - t0[0]) / max(t1[1] - t0[1], 1e-9)


def wait_for_quiet(max_busy: float, log, timeout_s: float = 4 * 3600) -> dict:
    """Wait until fewer than ``max_busy`` cores are busy over 5 s."""
    t_start = time.time()
    while True:
        a = cpu_times()
        time.sleep(5.0)
        b = busy_cores(a, cpu_times())
        if b <= max_busy:
            return {
                "busy_cores_before": round(b, 2),
                "loadavg_before": os.getloadavg(),
                "waited_s": round(time.time() - t_start, 1),
            }
        if time.time() - t_start > timeout_s:
            raise RuntimeError(
                f"machine still busy ({b:.1f} cores) after {timeout_s} s"
            )
        log(f"  {b:.1f} cores busy; waiting for the machine to be quiet")
        time.sleep(25.0)


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def layer_key(label: str) -> str:
    """Short near-field name from the engine's layer label."""
    for key in ("10 m", "80 m", "240 m", "LDEM_128", "5 m"):
        if key in label:
            return "LDEM_128" if key == "LDEM_128" else key
    return label or "none"


def near_field_mix(n_points: int = FULL_POINTS) -> Counter:
    """Near-field layer counts of the current sampler's seed-0 manifest (resolver only)."""
    res = sample_training_points(SamplingConfig(n_points=n_points, seed=0))
    return Counter(
        layer_key(json.loads(r.terrain_layers)[0]["label"])
        if r.terrain_layers != "[]"
        else "none"
        for r in res.rows
    )


def subset_manifest(manifest: Path, config: SamplingConfig, k: int, path: Path) -> Path:
    """The first ``k`` points of a fixed shuffle of the manifest."""
    rows = list(read_manifest(manifest))
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    return write_manifest([rows[i] for i in sorted(order[:k])], path, config)


def bootstrap_mean(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, x.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def horizon_stage(manifest: Path, run: Path, max_busy: float, log) -> dict:
    """Run the horizon stage once and time it, by near-field layer."""
    q = wait_for_quiet(max_busy, log)
    t0, c0, w0 = time.perf_counter(), cpu_times(), utc_now()
    B.build(manifest, run / "horizons", "horizons", log=log)
    wall = time.perf_counter() - t0
    busy = busy_cores(c0, cpu_times())
    hz = read_csv(run / "horizons" / "horizons.csv")
    by_layer: dict[str, list[float]] = defaultdict(list)
    for h in hz:
        if h["from_cache"] == "false" and h["status"] == "ok":
            by_layer[layer_key(h["near_field"])].append(float(h["seconds"]))
    return q | {
        "window_utc": [w0, utc_now()],
        "wall_s": wall,
        "busy_cores_during": busy,
        "status": Counter(h["status"] for h in hz),
        "from_cache": sum(h["from_cache"] == "true" for h in hz),
        "seconds_by_layer": {
            k: {
                "n": len(v),
                "mean": statistics.fmean(v),
                "median": statistics.median(v),
                "min": min(v),
                "max": max(v),
            }
            for k, v in sorted(by_layer.items())
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path.home() / "data" / "lunar-thermal-surrogate" / "scaling",
    )
    p.add_argument("--processes", default="1,4,8,12,24")
    p.add_argument("--points", type=int, default=48)
    p.add_argument("--samples-per-process", type=int, default=8)
    p.add_argument("--min-samples", type=int, default=24)
    p.add_argument("--max-busy", type=float, default=1.5)
    p.add_argument("--run", type=Path, help="reuse this run folder (resume)")
    p.add_argument("--no-figure", action="store_true")
    a = p.parse_args()

    def log(s: str) -> None:
        print(s, flush=True)

    run = a.run or a.out_root / f"run_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    run.mkdir(parents=True, exist_ok=True)
    result: dict = {"run": str(run), "seed": SEED, "cpu_count": os.cpu_count()}

    # Manifest.
    config = SamplingConfig(n_points=a.points, seed=SEED, n_windows=FULL_WINDOWS)
    manifest = run / "manifest" / "sampling_manifest.csv"
    if not manifest.is_file():
        rows = sample_training_points(config).rows
        write_manifest(rows, manifest, config)
    rows = read_manifest(manifest)
    result["manifest"] = {
        "path": str(manifest),
        "points": len(rows),
        "by_band": Counter(r.band for r in rows),
        "min_site_distance_km": min(r.nearest_site_distance_m for r in rows) / 1e3,
    }
    log(f"manifest: {len(rows)} points, {dict(result['manifest']['by_band'])}")

    # Horizon stage. Its result is kept, so a rerun of the series stage in
    # the same folder (--run) reports the first, uncached, horizon timings.
    hz_result = run / "horizons_result.json"
    if hz_result.is_file():
        result["horizons"] = json.loads(hz_result.read_text())
        log("horizon stage: timings from the first run in this folder")
    else:
        result["horizons"] = horizon_stage(manifest, run, a.max_busy, log)
        hz_result.write_text(json.dumps(result["horizons"], indent=2, default=str))
    log(json.dumps(result["horizons"], indent=1, default=str))

    # Series stage at each process count.
    runs = []
    for P in [int(x) for x in a.processes.split(",")]:
        n = min(len(rows) * FULL_WINDOWS, max(a.min_samples, a.samples_per_process * P))
        k = math.ceil(n / FULL_WINDOWS)
        sub = subset_manifest(manifest, config, k, run / "manifest" / f"p{P:02d}.csv")
        out = run / f"series_p{P:02d}"
        if out.exists():  # this script's own output from an earlier attempt
            shutil.rmtree(out)
        log(f"series stage: P = {P}, {k} points, {k * FULL_WINDOWS} samples")
        q = wait_for_quiet(a.max_busy, log)
        t0, c0, w0 = time.perf_counter(), cpu_times(), utc_now()
        B.build(sub, out, "series", P, log=log)
        wall = time.perf_counter() - t0
        busy = busy_cores(c0, cpu_times())
        s = read_csv(out / "samples.csv")
        f_s = np.array([float(x["forcing_s"]) for x in s])
        v_s = np.array([float(x["solve_s"]) for x in s])
        per = f_s + v_s
        if not runs:
            common = {x["sample_id"] for x in s}  # the smallest run's samples
        on_common = [i for i, x in enumerate(s) if x["sample_id"] in common]
        rec = q | {
            "processes": P,
            "points": k,
            "samples": len(s),
            "rejected_points": len(read_csv(out / "rejections.csv")),
            "unconverged": sum(x["converged"] != "true" for x in s),
            "window_utc": [w0, utc_now()],
            "wall_s": wall,
            "busy_cores_during": busy,
            "samples_per_s": len(s) / wall,
            "mean_sample_s": float(per.mean()),
            "mean_forcing_s": float(f_s.mean()),
            "mean_solve_s": float(v_s.mean()),
            "parallel_efficiency": float(per.sum() / (P * wall)),
            "steady_samples_per_s": P / float(per.mean()),
            "mean_sample_s_common": float(per[on_common].mean()),
            "solve_s_per_cycle_ms": 1e3
            * float(np.mean(v_s / np.array([int(x["n_cycles"]) for x in s]))),
            "peak_rss_mb_max": max(float(x["worker_peak_rss_mb"]) for x in s),
            "peak_rss_mb_median": statistics.median(
                float(x["worker_peak_rss_mb"]) for x in s
            ),
        }
        runs.append(rec)
        log(json.dumps(rec, indent=1, default=str))
    result["series"] = runs

    # Solve time and cycles against H and band, from the largest run.
    big = max(runs, key=lambda r: r["samples"])
    s = read_csv(run / f"series_p{big['processes']:02d}" / "samples.csv")
    one = [r for r in runs if r["processes"] == 1]
    s1 = read_csv(run / "series_p01" / "samples.csv") if one else []

    def table(samples, key):
        g = defaultdict(list)
        for x in samples:
            g[key(x)].append(x)
        return {
            name: {
                "n": len(v),
                "solve_s_mean": statistics.fmean(float(x["solve_s"]) for x in v),
                "cycles_median": statistics.median(int(x["n_cycles"]) for x in v),
                "cycles_max": max(int(x["n_cycles"]) for x in v),
            }
            for name, v in sorted(g.items())
        }

    def h_bin(x):
        h = float(x["H_m"])
        return (
            "0.02-0.053"
            if h < 0.0533
            else ("0.053-0.087" if h < 0.0867 else "0.087-0.12")
        )

    result["solve_by_band"] = {"run": big["processes"], **table(s, lambda x: x["band"])}
    result["solve_by_H"] = {"run": big["processes"], **table(s, h_bin)}
    if s1:
        result["solve_by_H_p01"] = table(s1, h_bin)
    hh = np.array([float(x["H_m"]) for x in s])
    cyc = np.array([int(x["n_cycles"]) for x in s])
    result["cycles_vs_H_corr"] = float(np.corrcoef(hh, cyc)[0, 1])

    # Full-run estimate.
    mix = near_field_mix()
    hz_s = result["horizons"]["seconds_by_layer"]
    fallback = statistics.fmean(v["mean"] for v in hz_s.values())
    hz_hours = (
        sum(c * hz_s.get(k, {"mean": fallback})["mean"] for k, c in mix.items()) / 3600
    )
    hz_lo = (
        sum(c * hz_s.get(k, {"min": fallback})["min"] for k, c in mix.items()) / 3600
    )
    hz_hi = (
        sum(c * hz_s.get(k, {"max": fallback})["max"] for k, c in mix.items()) / 3600
    )
    best = max(runs, key=lambda r: r["steady_samples_per_s"])
    sb = read_csv(run / f"series_p{best['processes']:02d}" / "samples.csv")
    per = np.array([float(x["forcing_s"]) + float(x["solve_s"]) for x in sb])
    lo, hi = bootstrap_mean(per)
    n_full = FULL_POINTS * FULL_WINDOWS
    P = best["processes"]
    series_h = n_full * per.mean() / P / 3600
    result["full_run_estimate"] = {
        "points": FULL_POINTS,
        "samples": n_full,
        f"near_field_mix_seed0_v{SAMPLER_VERSION}": dict(mix),
        "horizon_device_hours": hz_hours,
        "horizon_device_hours_range": [hz_lo, hz_hi],
        "best_processes": P,
        "series_device_hours": series_h,
        "series_device_hours_5_95": [n_full * lo / P / 3600, n_full * hi / P / 3600],
        "series_device_hours_end_to_end_rate": n_full / best["samples_per_s"] / 3600,
        "total_device_hours": hz_hours + series_h,
    }
    log(json.dumps(result["full_run_estimate"], indent=1))
    (run / "scaling.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    log(f"wrote {run / 'scaling.json'}")

    if not a.no_figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ps = [r["processes"] for r in runs]
        ax1.plot(ps, [r["samples_per_s"] for r in runs], "o-", label="end to end")
        ax1.plot(
            ps, [r["steady_samples_per_s"] for r in runs], "s--", label="steady state"
        )
        r1 = next((r for r in runs if r["processes"] == 1), None)
        if r1:
            ax1.plot(
                ps,
                [r1["steady_samples_per_s"] * x for x in ps],
                ":",
                c="grey",
                label="linear from P = 1",
            )
        ax1.set_xlabel("processes")
        ax1.set_ylabel("samples per second")
        ax1.set_title("Series stage throughput")
        ax1.legend()
        bands = sorted({x["band"] for x in s})
        for b in bands:
            xs = [x for x in s if x["band"] == b]
            ax2.scatter(
                [float(x["H_m"]) for x in xs],
                [int(x["n_cycles"]) for x in xs],
                s=12,
                label=b,
            )
        ax2.set_xlabel("H (m)")
        ax2.set_ylabel("spin-up cycles")
        ax2.set_title("Spin-up cycles against H, by band")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURE, dpi=120)
        log(f"wrote {FIGURE}")


if __name__ == "__main__":
    main()
