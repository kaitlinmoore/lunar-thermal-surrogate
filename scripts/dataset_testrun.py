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
   and the figures ``docs/figures/dataset_testrun_*.png``.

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
import json
import os
import sys
import time
from pathlib import Path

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


if __name__ == "__main__":
    main()
