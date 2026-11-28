"""Turn a sampling manifest into training data: flux, temperatures and metadata.

For every point and window of a manifest written by
`lunar_thermal.sample_sites.write_manifest`, the builder computes the absorbed
flux on the real terrain (`lunar_thermal.forcing.compute_forcing`) and the
periodic-steady-state temperatures it drives (`lunar_thermal.solver.
solve_periodic`), at the ground-truth settings below, and writes them to
compressed shards with a metadata table beside them. No physics is computed
here: this module only calls those two functions, checks what they return and
stores it.

Per sample (one point, one window):

* **Forcing:** `compute_forcing(lat, lon, 0.1 m, window start, a0=A0)` with
  its defaults: the terrain layers `TERRAIN_LAYERS` (the 10 m south polar map
  as near field where it holds the point's 5 km cap), 709 hourly instants over
  one mean synodic month, and the engine's own slope and aspect (no override).
* **Temperatures:** `solve_periodic(flux, dt, RegolithParams(H=H))` with H
  from the manifest, on the ground-truth grid `GROUND_TRUTH_GRID` (40 layers
  per skin depth, growth 20, bottom at 25 deep skin depths, 1.77 m) and
  `GROUND_TRUTH_SPINUP` (``max_cycles=2000``), reporting the surface and
  `OUTPUT_DEPTHS_M` (0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 1.30 m).

**Rejections** are counted by type and band and recorded, never dropped. A
point is rejected whole (all its windows) when any of its windows gives:

* ``horizon_gap``: the horizon has ray samples no terrain covered
  (`HorizonGapWarning`, or ``horizon_missing_samples > 0``);
* ``out_of_coverage``: `lss.ephem.OutOfCoverage` (window outside the SPICE
  kernels);
* ``horizon_unavailable``: `lss.horizon.HorizonUnavailable` (no terrain, with
  the engine's reason);
* ``forcing_value_error``: any other `ValueError` from `compute_forcing`, with
  its message (for example no facet within 0.0081 deg of the north pole);
* ``solver_error``: a `RuntimeError` from `solve_periodic` (a Newton step
  failed: a numerical problem, not slow spin-up).

An unconverged solve is not a rejection: the sample is stored with
``converged = false`` and its residual and drift, and the training loader
excludes it.

**Stages.** ``horizons`` computes every point's horizon in this process,
with the engine's ray-casting kernel on every core, and writes it to the
engine's cache (``LSS_DATA_DIR/cache/horizon/``). ``series`` computes the
forcing and the solve for every sample in a pool of processes with one thread
each (numba, OpenMP and BLAS threads set to 1 before the workers start); the
forcing reads the cached horizon. ``all`` runs both. The series stage works
without the horizon stage too, but then each worker casts horizons on one
thread.

**Output folder** (``--out``, outside the repo; by convention
``$HOME/data/lunar-thermal-surrogate/datasets/<name>/``):

* ``dataset_config.json``: everything that sets the output (`dataset_config`):
  manifest path and SHA-256, the sampler's config JSON, settings, regolith
  parameters other than H, forcing settings, ``ENGINE_SOURCE``, the repo's
  git commit and whether the tree had uncommitted changes, package versions.
  Written once; a later run with any difference (other than ``created_utc``)
  is refused.
* ``horizons.csv``: one row per point from the horizon stage
  (`HORIZON_FIELDS`): status, near-field layer, missing samples, seconds.
* ``shard_NNNNN.npz``, ``shard_NNNNN.samples.csv``,
  ``shard_NNNNN.rejections.csv`` and ``shard_NNNNN.done.json`` per shard.
  Shard ``k`` holds the points ``k * points_per_shard`` to ``(k + 1) *
  points_per_shard - 1`` of the manifest, in manifest order, with all their
  windows (default 250 points, so 1,000 samples at four windows a point).
* ``samples.csv``, ``rejections.csv`` and ``summary.json``: all shards
  together, written when every shard is done.

**Shard format** (contract for the training and evaluation code; format
version `FORMAT_VERSION`). Each ``.npz`` holds, for its ``n`` samples:

=========================  ==================  =======================================
key                        dtype, shape        content
=========================  ==================  =======================================
``t_s``                    float64 ``(n_t,)``  sample times, s since the window start
``depths_m``               float64 ``(n_d,)``  output depths, m
``sample_id``              str ``(n,)``        ``<point_id>-w<window index>``
``H_m``                    float64 ``(n,)``    regolith scale height, m
``converged``              bool ``(n,)``       spin-up converged (exclude if false)
``absorbed_flux``          float32 ``(n, n_t)``  W m^-2, the solver's input
``surface_temperature``    float32 ``(n, n_t)``  K
``depth_temperature``      float32 ``(n, n_t, n_d)``  K, at ``depths_m``
=========================  ==================  =======================================

with ``n_t = 709`` and ``dt = t_s[1] = 3598.65 s``. Row ``i`` of every array
is row ``i`` of ``shard_NNNNN.samples.csv`` (columns `SAMPLE_FIELDS`), and
``sample_id`` matches. Load with ``np.load(path, allow_pickle=False)``. Rows
are in manifest order, windows ascending. A rejected point has no rows; it is
in ``shard_NNNNN.rejections.csv`` (`REJECTION_FIELDS`). Shards may hold
unconverged samples; the loader must filter on ``converged``.

**Resuming.** A shard is finished when its ``done.json`` exists; it records
the shard's point ids and the SHA-256 of its three other files, and is
written last, after the others are complete. A finished shard is never
recomputed. A shard without ``done.json`` (interrupted) is computed again from
the start. Each file is written to a temporary name and renamed, so a file
under its final name is always complete. Rerunning a finished build changes
nothing.

**Reproducibility.** The solver and the forcing are deterministic, and the
order of rows is fixed by the manifest, so the same manifest and settings give
identical arrays and identical metadata, apart from the timing columns
(`TIMING_FIELDS`), whatever the process count.

Command line::

    uv run python -m lunar_thermal.build_dataset \\
        --manifest <dir>/sampling_manifest.csv \\
        --out $HOME/data/lunar-thermal-surrogate/datasets/<name> \\
        --stage {horizons,series,all} --processes N [--points-per-shard K]

The manifest's ``<name>.config.json`` (written by `write_manifest`) must sit
beside it. ``--check-column`` instead runs the column-depth check
(`column_depth_check`) and prints it.

Written with AI assistance (Claude Code).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np

from lss.ephem import OutOfCoverage
from lss.horizon import HorizonParams, HorizonUnavailable
from lunar_thermal.forcing import (
    ALBEDO_A,
    ALBEDO_B,
    DEFAULT_SAMPLES,
    ENGINE_SOURCE,
    SOLAR_CONSTANT,
    SYNODIC_MONTH_S,
    TERRAIN_LAYERS,
    Forcing,
    HorizonGapWarning,
    compute_forcing,
)
from lunar_thermal.properties import RegolithParams
from lunar_thermal.sample_sites import SPLITS, ManifestRow, check_rows, read_manifest
from lunar_thermal.solver import GridSettings, SpinupSettings, solve_periodic

#: Version of the shard format and metadata tables. Bump when a key, column
#: or meaning changes.
FORMAT_VERSION = "1"

#: Ground-truth spatial grid: 40 layers per skin depth and growth 20 (the
#: solver's grid-convergence study, docs/methodology.md, "Ground-truth
#: solver": about 0.046 K maximum surface error, against 0.19 K at the solver
#: defaults), and the bottom at 25 skin depths of the deep material
#: (1.77 m for one lunation, the same for every H: the deep skin depth is
#: evaluated far below the density profile). That puts the deepest output,
#: 1.30 m, about 7 deep skin depths above the bottom. Doubling the column
#: changes the 1.30 m temperature by under 0.01 K (`column_depth_check`;
#: docs/methodology.md, "Dataset generation").
GROUND_TRUTH_GRID = GridSettings(
    layers_per_skin_depth=40.0, growth=20.0, bottom_skin_depths=25.0
)

#: Ground-truth spin-up: the solver's tolerance (0.01 K) with room for the
#: deeper column's slower spin-up.
GROUND_TRUTH_SPINUP = SpinupSettings(max_cycles=2000)

#: Output depths, m (the surface is always stored). 1.30 m is the Apollo 17
#: heat-flow probe depth.
OUTPUT_DEPTHS_M: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 1.30)

#: Observer height above the local terrain, m (decided 2026-11-24).
OBSERVER_HEIGHT_M = 0.1

#: Default points per shard.
POINTS_PER_SHARD = 250

#: Rejection types, in reporting order.
REJECT_HORIZON_GAP = "horizon_gap"
REJECT_OUT_OF_COVERAGE = "out_of_coverage"
REJECT_HORIZON_UNAVAILABLE = "horizon_unavailable"
REJECT_FORCING_VALUE_ERROR = "forcing_value_error"
REJECT_SOLVER_ERROR = "solver_error"
REJECTION_TYPES = (
    REJECT_HORIZON_GAP,
    REJECT_OUT_OF_COVERAGE,
    REJECT_HORIZON_UNAVAILABLE,
    REJECT_FORCING_VALUE_ERROR,
    REJECT_SOLVER_ERROR,
)

#: Per-sample metadata columns, in order: (name, description). Columns in
#: `TIMING_FIELDS` vary from run to run; every other column is reproducible.
SAMPLE_SCHEMA: tuple[tuple[str, str], ...] = (
    ("sample_id", "str: '<point_id>-w<window index>'"),
    ("shard", "int: shard number"),
    ("row", "int: row in the shard's arrays"),
    ("point_id", "str: manifest point id"),
    ("window_index", "int: index into the point's window starts, from 0"),
    ("band", "str: manifest band"),
    ("split", "str: 'train' or 'dev'"),
    ("lat_deg", "float: planetocentric latitude, degrees"),
    ("lon_deg", "float: east longitude, degrees"),
    ("window_start_utc", "str: ISO 8601 UTC"),
    ("H_m", "float: regolith scale height, m"),
    ("albedo_A0", "float: normal bolometric albedo A0"),
    ("slope_deg", "float: facet slope from the engine, degrees"),
    ("aspect_deg", "float: facet aspect (downhill azimuth), degrees from north"),
    ("facet_layer", "str: terrain layer the facet was read from"),
    ("facet_baseline_ew_m", "float: east-west extent of the slope differences, m"),
    ("facet_baseline_ns_m", "float: north-south extent of the slope differences, m"),
    ("terrain_layers", "str: JSON list of the horizon's terrain stack (forcing)"),
    ("fidelity_tier", "str: the engine's fidelity tier"),
    ("fidelity_summary", "str: the engine's fidelity summary"),
    ("horizon_missing_samples", "int: ray samples with no terrain (always 0 here)"),
    ("horizon_total_samples", "int: all ray samples of the horizon"),
    ("surface_height_m", "float: terrain height above the 1737.4 km sphere, m"),
    ("mean_flux_W_m2", "float: mean absorbed flux over the window, W m^-2"),
    ("sunlit_fraction", "float: share of samples with absorbed flux > 0"),
    ("converged", "bool: spin-up converged; the loader excludes false"),
    ("residual_K", "float: largest change over the final cycle, K"),
    ("drift_estimate_K", "float: projected further drift, K"),
    ("n_cycles", "int: spin-up cycles run"),
    ("extrapolations", "int: spin-up extrapolations"),
    ("solver_substeps", "int: internal steps per forcing interval"),
    ("grid_nodes", "int: nodes in the solver's column"),
    ("column_bottom_m", "float: depth of the column's bottom node, m"),
    ("nearest_site_id", "str: nearest held-out site (from the manifest)"),
    ("nearest_site_distance_m", "float: distance to it, m (from the manifest)"),
    ("horizon_from_cache", "bool: horizon already cached when the forcing ran"),
    ("forcing_s", "float: wall-clock seconds in compute_forcing"),
    ("solve_s", "float: wall-clock seconds in solve_periodic"),
    ("worker_peak_rss_mb", "float: the worker's peak resident memory so far, MB"),
)
SAMPLE_FIELDS: tuple[str, ...] = tuple(name for name, _ in SAMPLE_SCHEMA)
TIMING_FIELDS: tuple[str, ...] = (
    "horizon_from_cache",
    "forcing_s",
    "solve_s",
    "worker_peak_rss_mb",
)

#: Rejection table columns: one row per rejected point.
REJECTION_SCHEMA: tuple[tuple[str, str], ...] = (
    ("point_id", "str: manifest point id"),
    ("shard", "int: shard number"),
    ("band", "str: manifest band"),
    ("split", "str: 'train' or 'dev'"),
    ("lat_deg", "float: latitude, degrees"),
    ("lon_deg", "float: longitude, degrees"),
    ("type", f"str: one of {', '.join(REJECTION_TYPES)}"),
    ("window_index", "int: the first window that gave the rejection"),
    ("window_start_utc", "str: its start"),
    ("windows_rejected", "int: how many of the point's windows were rejected"),
    ("horizon_missing_samples", "int: missing ray samples (horizon_gap), else 0"),
    ("message", "str: the exception or warning text"),
)
REJECTION_FIELDS: tuple[str, ...] = tuple(name for name, _ in REJECTION_SCHEMA)

#: Horizon-stage table columns: one row per point.
HORIZON_FIELDS: tuple[str, ...] = (
    "point_id",
    "band",
    "lat_deg",
    "lon_deg",
    "status",  # "ok", "gap", "unavailable" or "error"
    "near_field",
    "near_field_resolution_m",
    "from_cache",
    "missing_samples",
    "total_samples",
    "seconds",
    "message",
)

#: Thread-count variables set to 1 in the series stage's worker processes.
_THREAD_VARS = (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class BuildSettings:
    """Everything the builder itself sets (the manifest sets the rest).

    The defaults are the ground-truth settings. Tests pass coarser solver
    settings to run quickly; whatever is used is recorded in the dataset
    config.

    Attributes:
        observer_height_m: Observer height above the terrain, m.
        n_samples: Forcing samples per window.
        period_s: Window length, s.
        grid: Solver grid (`GROUND_TRUTH_GRID`).
        spinup: Solver spin-up (`GROUND_TRUTH_SPINUP`).
        output_depths_m: Depths stored besides the surface, m.
        points_per_shard: Points per shard (all of a point's windows go to
            its shard).
    """

    observer_height_m: float = OBSERVER_HEIGHT_M
    n_samples: int = DEFAULT_SAMPLES
    period_s: float = SYNODIC_MONTH_S
    grid: GridSettings = GROUND_TRUTH_GRID
    spinup: SpinupSettings = GROUND_TRUTH_SPINUP
    output_depths_m: tuple[float, ...] = OUTPUT_DEPTHS_M
    points_per_shard: int = POINTS_PER_SHARD

    def __post_init__(self) -> None:
        if self.points_per_shard < 1:
            raise ValueError("points_per_shard must be at least 1")
        if list(self.output_depths_m) != sorted(set(self.output_depths_m)):
            raise ValueError("output_depths_m must be strictly increasing")

    def to_json_dict(self) -> dict:
        d = asdict(self)
        d["output_depths_m"] = list(self.output_depths_m)
        return d


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_state() -> dict:
    """The repo's commit and whether tracked files have uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(_REPO_ROOT), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit, "dirty": dirty}


def _package_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("lunar-thermal-surrogate", "numpy", "numba", "spiceypy", "rasterio"):
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out


def manifest_config_path(manifest: Path) -> Path:
    """The config JSON `write_manifest` writes beside a manifest."""
    return Path(manifest).with_suffix(".config.json")


def dataset_config(
    manifest: Path,
    rows: Sequence[ManifestRow],
    settings: BuildSettings,
    forcing_fn: Callable = compute_forcing,
) -> dict:
    """The dataset config: everything that determines the output.

    ``created_utc`` is informational and the only key not compared on
    resume. ``forcing`` names the forcing function, so a build with a
    stand-in (tests) can never be mistaken for, or resumed as, a real one.
    """
    manifest = Path(manifest).resolve()
    cfg_path = manifest_config_path(manifest)
    regolith = asdict(RegolithParams())
    regolith.pop("H")
    cfg = {
        "format_version": FORMAT_VERSION,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest": {
            "path": str(manifest),
            "sha256": _sha256(manifest),
            "config_path": str(cfg_path),
            "n_points": len(rows),
            "n_samples": sum(len(r.window_starts_utc) for r in rows),
        },
        "sampler_config": json.loads(cfg_path.read_text(encoding="utf-8")),
        "settings": settings.to_json_dict(),
        "regolith_params_except_H": regolith,
        "forcing": {
            "function": f"{forcing_fn.__module__}.{forcing_fn.__qualname__}",
            "terrain_layers": [
                {"label": s.label, "file_id": s.file_id} for s in TERRAIN_LAYERS
            ],
            "horizon_params": asdict(HorizonParams()),
            "slope_aspect": "engine (no override)",
            "albedo_a": ALBEDO_A,
            "albedo_b": ALBEDO_B,
            "solar_constant": SOLAR_CONSTANT,
        },
        "engine_source": ENGINE_SOURCE,
        "git": _git_state(),
        "packages": _package_versions(),
    }
    # As it reads back from JSON (tuples become lists), so configs compare.
    return json.loads(json.dumps(cfg))


def _comparable(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "created_utc"}


def _config_diff(old: dict, new: dict, prefix: str = "") -> list[str]:
    """Dotted keys whose values differ between two configs."""
    out = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += _config_diff(a, b, f"{prefix}{k}.")
        elif a != b:
            out.append(f"{prefix}{k}")
    return out


def _write_atomic(path: Path, data: bytes) -> None:
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def _ensure_config(out: Path, cfg: dict) -> None:
    """Write the dataset config, or refuse if a different one is there."""
    path = out / "dataset_config.json"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = _config_diff(_comparable(old), _comparable(cfg))
        if diff:
            raise ValueError(
                f"{path} was written with a different config; refusing to resume. "
                f"Differences: {', '.join(diff)}"
            )
        return
    out.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, (json.dumps(cfg, indent=2) + "\n").encode())


# --------------------------------------------------------------------------- manifest


def load_rows(manifest: Path) -> tuple[ManifestRow, ...]:
    """Read a manifest and refuse it unless every row is a train or dev point.

    Refuses analysis-only rows and any split other than train and dev,
    naming every bad row, then re-runs the manifest writer's leakage checks
    (`check_rows`: distance to every held-out site against the row's
    exclusion radius, no 5 m site map). The config JSON must sit beside it.
    """
    manifest = Path(manifest)
    if not manifest_config_path(manifest).is_file():
        raise ValueError(
            f"{manifest_config_path(manifest)} not found: build only from manifests "
            "written by sample_sites.write_manifest with its config"
        )
    rows = read_manifest(manifest)
    bad = [r.point_id for r in rows if r.analysis_only or r.split not in SPLITS]
    if bad:
        raise ValueError(
            f"{manifest}: {len(bad)} rows are analysis-only or not in train/dev "
            f"(first: {', '.join(bad[:5])}); the builder takes train and dev rows only"
        )
    return check_rows(rows)


def _check_out_dir(out: Path) -> Path:
    out = Path(out).resolve()
    if out == _REPO_ROOT or _REPO_ROOT in out.parents:
        raise ValueError(f"{out} is inside the repo; datasets stay outside it")
    return out


# --------------------------------------------------------------------------- tasks


@dataclass(frozen=True)
class SampleTask:
    """One point and window to compute; everything a worker needs."""

    shard: int
    point_index: int  # position in the manifest
    window_index: int
    point_id: str
    band: str
    split: str
    lat_deg: float
    lon_deg: float
    window_start_utc: str
    H_m: float
    albedo_A0: float
    nearest_site_id: str
    nearest_site_distance_m: float

    @property
    def sample_id(self) -> str:
        return f"{self.point_id}-w{self.window_index}"


@dataclass
class SampleResult:
    """What a worker returns: arrays and metadata, or a rejection."""

    task: SampleTask
    rejection: str | None = None  # a REJECTION_TYPES value
    message: str = ""
    missing_samples: int = 0
    t_s: np.ndarray | None = None
    absorbed_flux: np.ndarray | None = None
    surface_temperature: np.ndarray | None = None
    depth_temperature: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def shard_points(n_points: int, points_per_shard: int) -> list[range]:
    """Manifest positions of each shard's points."""
    return [
        range(i, min(i + points_per_shard, n_points))
        for i in range(0, n_points, points_per_shard)
    ]


def tasks_for(
    rows: Sequence[ManifestRow], shard: int, positions: Iterable[int]
) -> list[SampleTask]:
    """The samples of one shard's points, in manifest order, windows ascending."""
    out = []
    for i in positions:
        r = rows[i]
        for w, start in enumerate(r.window_starts_utc):
            out.append(
                SampleTask(
                    shard=shard,
                    point_index=i,
                    window_index=w,
                    point_id=r.point_id,
                    band=r.band,
                    split=r.split,
                    lat_deg=r.lat_deg,
                    lon_deg=r.lon_deg,
                    window_start_utc=start,
                    H_m=r.H_m,
                    albedo_A0=r.albedo_A0,
                    nearest_site_id=r.nearest_site_id,
                    nearest_site_distance_m=r.nearest_site_distance_m,
                )
            )
    return out


def _parse_utc(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _peak_rss_mb() -> float:
    """This process's peak resident memory, MB.

    From ``VmHWM`` in /proc/self/status, which starts afresh in a spawned
    worker. ``ru_maxrss`` would not do there: Linux keeps it across the exec,
    so a spawned worker would report its parent's peak.
    """
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0  # kB
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_sample(
    task: SampleTask,
    settings: BuildSettings,
    forcing_fn: Callable = compute_forcing,
) -> SampleResult:
    """Forcing and solve for one sample; a rejection instead if either refuses.

    Warnings from the forcing are recorded rather than shown: a
    `HorizonGapWarning` (or a nonzero missing-sample count) is a rejection.
    The solver's unconverged-spin-up `RuntimeWarning` is also recorded, since
    the result carries the flag.
    """
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            f: Forcing = forcing_fn(
                task.lat_deg,
                task.lon_deg,
                settings.observer_height_m,
                _parse_utc(task.window_start_utc),
                a0=task.albedo_A0,
                n_samples=settings.n_samples,
                period_s=settings.period_s,
            )
    except OutOfCoverage as e:
        return SampleResult(task, REJECT_OUT_OF_COVERAGE, str(e))
    except HorizonUnavailable as e:  # a ValueError: caught before the general case
        return SampleResult(task, REJECT_HORIZON_UNAVAILABLE, str(e))
    except ValueError as e:
        return SampleResult(task, REJECT_FORCING_VALUE_ERROR, str(e))
    forcing_s = time.perf_counter() - t0
    gaps = [str(w.message) for w in caught if issubclass(w.category, HorizonGapWarning)]
    if gaps or f.horizon_missing_samples > 0:
        return SampleResult(
            task,
            REJECT_HORIZON_GAP,
            gaps[0] if gaps else f"{f.horizon_missing_samples} missing ray samples",
            missing_samples=int(f.horizon_missing_samples),
        )

    t1 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res = solve_periodic(
                f.absorbed_flux,
                f.dt_s,
                RegolithParams(H=task.H_m),
                settings.grid,
                settings.spinup,
                settings.output_depths_m,
            )
    except RuntimeError as e:
        return SampleResult(task, REJECT_SOLVER_ERROR, str(e))
    solve_s = time.perf_counter() - t1

    flux = np.asarray(f.absorbed_flux)
    meta = {
        "sample_id": task.sample_id,
        "shard": task.shard,
        "point_id": task.point_id,
        "window_index": task.window_index,
        "band": task.band,
        "split": task.split,
        "lat_deg": task.lat_deg,
        "lon_deg": task.lon_deg,
        "window_start_utc": task.window_start_utc,
        "H_m": task.H_m,
        "albedo_A0": task.albedo_A0,
        "slope_deg": f.facet.slope_deg,
        "aspect_deg": f.facet.aspect_deg,
        "facet_layer": f.facet.layer,
        "facet_baseline_ew_m": float(f.facet.baseline_m[0]),
        "facet_baseline_ns_m": float(f.facet.baseline_m[1]),
        "terrain_layers": json.dumps(list(f.terrain_layers), separators=(",", ":")),
        "fidelity_tier": f.fidelity_tier or "",
        "fidelity_summary": f.fidelity_summary or "",
        "horizon_missing_samples": int(f.horizon_missing_samples),
        "horizon_total_samples": int(f.horizon_total_samples),
        "surface_height_m": float(f.surface_height_m),
        "mean_flux_W_m2": float(flux.mean()),
        "sunlit_fraction": float(np.count_nonzero(flux > 0.0) / flux.size),
        "converged": bool(res.converged),
        "residual_K": float(res.residual),
        "drift_estimate_K": float(res.drift_estimate),
        "n_cycles": int(res.n_cycles),
        "extrapolations": int(res.extrapolations),
        "solver_substeps": int(res.substeps),
        "grid_nodes": int(res.grid.size),
        "column_bottom_m": float(res.grid[-1]),
        "nearest_site_id": task.nearest_site_id,
        "nearest_site_distance_m": task.nearest_site_distance_m,
        "horizon_from_cache": bool(f.horizon_from_cache),
        "forcing_s": forcing_s,
        "solve_s": solve_s,
        "worker_peak_rss_mb": _peak_rss_mb(),
    }
    return SampleResult(
        task,
        t_s=np.asarray(f.t_s, dtype=np.float64),
        absorbed_flux=flux.astype(np.float32),
        surface_temperature=res.surface_temperature.astype(np.float32),
        depth_temperature=res.depth_temperature.astype(np.float32),
        meta=meta,
    )


# --------------------------------------------------------------------------- shards


def _shard_stem(out: Path, shard: int) -> Path:
    return out / f"shard_{shard:05d}"


def shard_done(out: Path, shard: int, point_ids: Sequence[str]) -> bool:
    """Whether a shard is finished: its done file exists and lists these points."""
    path = _shard_stem(out, shard).with_suffix(".done.json")
    if not path.is_file():
        return False
    done = json.loads(path.read_text(encoding="utf-8"))
    if done.get("point_ids") != list(point_ids):
        raise ValueError(f"{path} lists different points than the manifest's shard")
    return True


def _cell(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _csv_bytes(fields: Sequence[str], rows: Iterable[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(fields)
    for r in rows:
        w.writerow(_cell(r[k]) for k in fields)
    return buf.getvalue().encode("utf-8")


def assemble_shard(
    results: Sequence[SampleResult], settings: BuildSettings
) -> tuple[dict, list[dict], list[dict]]:
    """Arrays, sample rows and rejection rows for one shard's results.

    Results are put in manifest order. A point with any rejected window is
    rejected whole: one rejection row (its first rejected window's type and
    message), and none of its windows are stored.
    """
    by_point: dict[int, list[SampleResult]] = defaultdict(list)
    for r in results:
        by_point[r.task.point_index].append(r)
    kept: list[SampleResult] = []
    rejections: list[dict] = []
    for i in sorted(by_point):
        rs = sorted(by_point[i], key=lambda r: r.task.window_index)
        bad = [r for r in rs if r.rejection is not None]
        if bad:
            first, t = bad[0], bad[0].task
            rejections.append(
                {
                    "point_id": t.point_id,
                    "shard": t.shard,
                    "band": t.band,
                    "split": t.split,
                    "lat_deg": t.lat_deg,
                    "lon_deg": t.lon_deg,
                    "type": first.rejection,
                    "window_index": t.window_index,
                    "window_start_utc": t.window_start_utc,
                    "windows_rejected": len(bad),
                    "horizon_missing_samples": first.missing_samples,
                    "message": first.message.replace("\n", " "),
                }
            )
        else:
            kept.extend(rs)

    n_t, n_d = settings.n_samples, len(settings.output_depths_m)
    t_s = kept[0].t_s if kept else np.arange(n_t) * (settings.period_s / n_t)
    arrays = {
        "t_s": np.asarray(t_s, dtype=np.float64),
        "depths_m": np.asarray(settings.output_depths_m, dtype=np.float64),
        "sample_id": np.array([r.task.sample_id for r in kept], dtype=np.str_),
        "H_m": np.array([r.task.H_m for r in kept], dtype=np.float64),
        "converged": np.array([r.meta["converged"] for r in kept], dtype=bool),
        "absorbed_flux": np.stack([r.absorbed_flux for r in kept])
        if kept
        else np.zeros((0, n_t), np.float32),
        "surface_temperature": np.stack([r.surface_temperature for r in kept])
        if kept
        else np.zeros((0, n_t), np.float32),
        "depth_temperature": np.stack([r.depth_temperature for r in kept])
        if kept
        else np.zeros((0, n_t, n_d), np.float32),
    }
    for r in kept:
        if not np.array_equal(r.t_s, arrays["t_s"]):
            raise RuntimeError(f"{r.task.sample_id}: time axis differs within a shard")
    samples = []
    for row, r in enumerate(kept):
        m = dict(r.meta)
        m["row"] = row
        samples.append(m)
    return arrays, samples, rejections


def write_shard(
    out: Path,
    shard: int,
    point_ids: Sequence[str],
    results: Sequence[SampleResult],
    settings: BuildSettings,
) -> dict:
    """Write one shard's files, the done file last. Returns the done record."""
    arrays, samples, rejections = assemble_shard(results, settings)
    stem = _shard_stem(out, shard)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    files = {
        stem.with_suffix(".npz"): buf.getvalue(),
        stem.with_suffix(".samples.csv"): _csv_bytes(SAMPLE_FIELDS, samples),
        stem.with_suffix(".rejections.csv"): _csv_bytes(REJECTION_FIELDS, rejections),
    }
    for path, data in files.items():
        _write_atomic(path, data)
    done = {
        "shard": shard,
        "point_ids": list(point_ids),
        "n_samples": len(samples),
        "n_rejected_points": len(rejections),
        "n_unconverged": sum(1 for s in samples if not s["converged"]),
        "sha256": {p.name: hashlib.sha256(d).hexdigest() for p, d in files.items()},
    }
    _write_atomic(
        stem.with_suffix(".done.json"), (json.dumps(done, indent=2) + "\n").encode()
    )
    return done


def read_shard(out: Path, shard: int) -> tuple[dict, list[dict], list[dict]]:
    """Arrays, sample rows and rejection rows of a written shard (as strings)."""
    stem = _shard_stem(out, shard)
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    with stem.with_suffix(".samples.csv").open(newline="", encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    with stem.with_suffix(".rejections.csv").open(newline="", encoding="utf-8") as f:
        rejections = list(csv.DictReader(f))
    return arrays, samples, rejections


# --------------------------------------------------------------------------- stages


def _default_horizon_record(row: ManifestRow, height_m: float) -> dict:
    """Compute (or load) one point's horizon into the engine's cache."""
    from lss.horizon.cache import cache_path, cached_horizon, key_spec
    from lss.registry.terrain import resolve

    params = HorizonParams()
    rec = {"near_field": "", "near_field_resolution_m": math.nan, "from_cache": False}
    rec |= {"missing_samples": 0, "total_samples": 0, "message": ""}
    t0 = time.perf_counter()
    try:
        stack = resolve(row.lat_deg, row.lon_deg, params.max_range_m, TERRAIN_LAYERS)
        if stack.supported:
            rec["near_field"] = stack.layers[0].spec.label
            rec["near_field_resolution_m"] = float(stack.layers[0].spec.resolution_m)
            spec = key_spec(row.lat_deg, row.lon_deg, height_m, params, stack)
            rec["from_cache"] = cache_path(spec).is_file()
        h = cached_horizon(row.lat_deg, row.lon_deg, height_m, params, TERRAIN_LAYERS)
    except HorizonUnavailable as e:
        rec |= {"status": "unavailable", "message": str(e)}
    except ValueError as e:
        rec |= {"status": "error", "message": str(e)}
    else:
        rec["missing_samples"] = int(h.missing_samples)
        rec["total_samples"] = int(h.total_samples)
        rec["status"] = "gap" if h.missing_samples else "ok"
    rec["seconds"] = time.perf_counter() - t0
    return rec


def run_horizon_stage(
    rows: Sequence[ManifestRow],
    out: Path,
    settings: BuildSettings,
    horizon_fn: Callable[[ManifestRow, float], dict] = _default_horizon_record,
    log: Callable[[str], None] = print,
) -> bool:
    """Horizons for every point, in this process (the kernel uses every core).

    Writes ``horizons.csv`` when every point is done; skipped if it already
    lists every point. Returns whether anything was computed. A refused or
    gapped horizon is only recorded here; the series stage rejects the point.
    """
    path = out / "horizons.csv"
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as f:
            have = [r["point_id"] for r in csv.DictReader(f)]
        if have == [r.point_id for r in rows]:
            log(f"horizons: {path} already lists all {len(rows)} points")
            return False
    recs = []
    t0 = time.perf_counter()
    for k, r in enumerate(rows):
        rec = dict.fromkeys(HORIZON_FIELDS, "") | horizon_fn(
            r, settings.observer_height_m
        )
        rec |= {
            "point_id": r.point_id,
            "band": r.band,
            "lat_deg": r.lat_deg,
            "lon_deg": r.lon_deg,
        }
        rec["message"] = str(rec.get("message", "")).replace("\n", " ")
        recs.append(rec)
        if (k + 1) % 50 == 0 or k + 1 == len(rows):
            log(f"horizons: {k + 1}/{len(rows)} in {time.perf_counter() - t0:.0f} s")
    _write_atomic(path, _csv_bytes(HORIZON_FIELDS, recs))
    return True


@contextlib.contextmanager
def _single_thread_env() -> Iterator[None]:
    """Thread-count variables at 1 while worker processes are started and run."""
    old = {k: os.environ.get(k) for k in _THREAD_VARS}
    os.environ.update(dict.fromkeys(_THREAD_VARS, "1"))
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _init_worker() -> None:
    import numba

    numba.set_num_threads(1)


def _run_task(args: tuple[SampleTask, BuildSettings, Callable]) -> SampleResult:
    return run_sample(*args)


def _results(
    tasks: Sequence[SampleTask],
    settings: BuildSettings,
    processes: int,
    forcing_fn: Callable,
) -> Iterator[SampleResult]:
    """Run tasks in this process (``processes == 1``) or a spawned pool."""
    if processes == 1:
        # In this process, with numba on one thread as in a worker (only the
        # horizon kernel is parallel, and it runs here only if a horizon is
        # missing from the cache).
        import numba

        n_threads = numba.get_num_threads()
        numba.set_num_threads(1)
        try:
            for t in tasks:
                yield run_sample(t, settings, forcing_fn)
        finally:
            numba.set_num_threads(n_threads)
        return
    import multiprocessing as mp

    with _single_thread_env():
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes, initializer=_init_worker) as pool:
            yield from pool.imap_unordered(
                _run_task, [(t, settings, forcing_fn) for t in tasks], chunksize=1
            )


def run_series_stage(
    rows: Sequence[ManifestRow],
    out: Path,
    settings: BuildSettings,
    processes: int,
    forcing_fn: Callable = compute_forcing,
    log: Callable[[str], None] = print,
) -> list[int]:
    """Forcing and solve for every unfinished shard. Returns the shards written."""
    plan = shard_points(len(rows), settings.points_per_shard)
    ids = [[rows[i].point_id for i in pos] for pos in plan]
    todo = [k for k in range(len(plan)) if not shard_done(out, k, ids[k])]
    if not todo:
        log(f"series: all {len(plan)} shards already done")
        return []
    tasks = [t for k in todo for t in tasks_for(rows, k, plan[k])]
    expected = Counter(t.shard for t in tasks)
    pending: dict[int, list[SampleResult]] = defaultdict(list)
    written = []
    log(
        f"series: {len(tasks)} samples in {len(todo)} of {len(plan)} shards, "
        f"{processes} processes"
    )
    t0 = time.perf_counter()
    for n, res in enumerate(_results(tasks, settings, processes, forcing_fn), 1):
        k = res.task.shard
        pending[k].append(res)
        if len(pending[k]) == expected[k]:
            done = write_shard(out, k, ids[k], pending.pop(k), settings)
            written.append(k)
            log(
                f"series: shard {k} written ({done['n_samples']} samples, "
                f"{done['n_rejected_points']} points rejected, "
                f"{done['n_unconverged']} unconverged)"
            )
        if n % 100 == 0 or n == len(tasks):
            el = time.perf_counter() - t0
            log(f"series: {n}/{len(tasks)} samples, {el:.0f} s, {n / el:.3f} /s")
    return written


def summarize(rows: Sequence[ManifestRow], out: Path, settings: BuildSettings) -> dict:
    """Concatenate the shard tables and count samples, rejections, convergence."""
    plan = shard_points(len(rows), settings.points_per_shard)
    samples: list[dict] = []
    rejections: list[dict] = []
    for k in range(len(plan)):
        _, s, r = read_shard(out, k)
        samples += s
        rejections += r
    bands = list(dict.fromkeys(r.band for r in rows))
    pts = Counter((r.band, r.split) for r in rows)
    smp = Counter((s["band"], s["split"]) for s in samples)
    unconv = Counter(s["band"] for s in samples if s["converged"] != "true")
    rej = Counter((r["band"], r["type"]) for r in rejections)
    summary = {
        "n_points": len(rows),
        "n_samples": len(samples),
        "n_rejected_points": len(rejections),
        "n_unconverged": sum(unconv.values()),
        "by_band": {
            b: {
                "points": {sp: pts[b, sp] for sp in SPLITS},
                "samples": {sp: smp[b, sp] for sp in SPLITS},
                "rejected_points": {t: rej[b, t] for t in REJECTION_TYPES},
                "unconverged": unconv[b],
            }
            for b in bands
        },
    }
    _write_atomic(out / "samples.csv", _csv_bytes(SAMPLE_FIELDS, samples))
    _write_atomic(out / "rejections.csv", _csv_bytes(REJECTION_FIELDS, rejections))
    _write_atomic(out / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    return summary


def build(
    manifest: Path,
    out: Path,
    stage: str = "all",
    processes: int = 1,
    settings: BuildSettings | None = None,
    forcing_fn: Callable = compute_forcing,
    horizon_fn: Callable[[ManifestRow, float], dict] = _default_horizon_record,
    log: Callable[[str], None] = print,
) -> dict | None:
    """Build (or resume) a dataset. Returns the summary once every shard is done.

    ``forcing_fn`` and ``horizon_fn`` are for tests (a synthetic stand-in);
    the forcing function's name is part of the dataset config. With
    ``processes > 1`` they must be importable by name in a fresh process.
    """
    if stage not in ("horizons", "series", "all"):
        raise ValueError("stage must be 'horizons', 'series' or 'all'")
    if processes < 1:
        raise ValueError("processes must be at least 1")
    settings = settings or BuildSettings()
    out = _check_out_dir(out)
    rows = load_rows(manifest)
    _ensure_config(out, dataset_config(manifest, rows, settings, forcing_fn))
    if stage in ("horizons", "all"):
        run_horizon_stage(rows, out, settings, horizon_fn, log)
    if stage == "horizons":
        return None
    written = run_series_stage(rows, out, settings, processes, forcing_fn, log)
    if written or not (out / "summary.json").is_file():
        return summarize(rows, out, settings)
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- checks


def column_depth_check(
    absorbed_flux: np.ndarray,
    dt: float,
    H_values: Sequence[float] = (0.02, 0.12),
    grid: GridSettings = GROUND_TRUTH_GRID,
    spinup: SpinupSettings = GROUND_TRUTH_SPINUP,
    reference_max_cycles: int = 40_000,
    depth_m: float = OUTPUT_DEPTHS_M[-1],
) -> list[dict]:
    """The 1.30 m temperature with the column as set and with its depth doubled.

    The doubled column spins up much more slowly (no extrapolation once the
    slow mode's decay ratio passes 0.98), so it runs with
    ``reference_max_cycles``. Returns one record per H with both runs' cycles,
    convergence and residual, and the largest and mean absolute difference at
    ``depth_m`` over the period, K.
    """
    out = []
    deep = GridSettings(
        grid.layers_per_skin_depth,
        grid.growth,
        2.0 * grid.bottom_skin_depths,
        grid.max_step,
        grid.reference_temperature,
    )
    ref_spin = SpinupSettings(
        spinup.tolerance,
        reference_max_cycles,
        spinup.min_cycles,
        spinup.accelerate,
        spinup.initial_temperature,
    )
    for H in H_values:
        p = RegolithParams(H=H)
        runs = {}
        for name, g, s in (("set", grid, spinup), ("doubled", deep, ref_spin)):
            t0 = time.perf_counter()
            r = solve_periodic(absorbed_flux, dt, p, g, s, (depth_m,))
            runs[name] = (r, time.perf_counter() - t0)
        (a, ta), (b, tb) = runs["set"], runs["doubled"]
        d = a.depth_temperature[:, 0] - b.depth_temperature[:, 0]
        out.append(
            {
                "H_m": H,
                "bottom_m": float(a.grid[-1]),
                "doubled_bottom_m": float(b.grid[-1]),
                "cycles": a.n_cycles,
                "doubled_cycles": b.n_cycles,
                "converged": a.converged,
                "doubled_converged": b.converged,
                "seconds": ta,
                "doubled_seconds": tb,
                "T_mean_K": float(a.depth_temperature[:, 0].mean()),
                "max_abs_diff_K": float(np.abs(d).max()),
                "mean_abs_diff_K": float(np.abs(d).mean()),
            }
        )
    return out


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", type=Path, help="sampling manifest CSV")
    p.add_argument("--out", type=Path, help="dataset folder (outside the repo)")
    p.add_argument("--stage", choices=("horizons", "series", "all"), default="all")
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    p.add_argument("--points-per-shard", type=int, default=POINTS_PER_SHARD)
    p.add_argument(
        "--check-column",
        action="store_true",
        help="run the column-depth check on equatorial and dark forcing, then exit",
    )
    a = p.parse_args(argv)
    if a.check_column:
        n = DEFAULT_SAMPLES
        dt = SYNODIC_MONTH_S / n
        # Flat equator at equinox (as tests/synthetic_forcing.py), A0 = 0.12.
        h = 2.0 * np.pi * np.arange(n) / n
        cos_i = np.cos(h)
        inc = np.arccos(np.clip(cos_i, 0.0, 1.0))
        alb = (
            0.12
            + ALBEDO_A * (inc / (np.pi / 4)) ** 3
            + ALBEDO_B * (inc / (np.pi / 2)) ** 8
        )
        flux = np.where(cos_i > 0, SOLAR_CONSTANT * cos_i * (1.0 - alb), 0.0)
        for name, fx in (("equatorial", flux), ("dark", np.zeros(n))):
            for rec in column_depth_check(fx, dt):
                print(json.dumps({"forcing": name} | rec))
        return
    if a.manifest is None or a.out is None:
        p.error("--manifest and --out are required")
    summary = build(
        a.manifest,
        a.out,
        a.stage,
        a.processes,
        BuildSettings(points_per_shard=a.points_per_shard),
        log=lambda s: print(s, file=sys.stderr, flush=True),
    )
    if summary is not None:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
