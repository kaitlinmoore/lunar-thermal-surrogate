"""Where on the Moon the training and development samples come from.

This module chooses the training and development points for the surrogate's
dataset and writes them to a manifest that the dataset builder reads. It is the
project's leakage guard: the 23 held-out sites are the test set, so no training
or development point may lie within the exclusion radius of any of them.

What it does, in order (sampler version 2):

1. **Bands.** Points are split between latitude bands in fixed shares (a
   `Band` table, data rather than code branches). The default table,
   `BANDS_V2`, follows the latitude regimes of the held-out sites and has a
   near-pole sub-band, 90-86 S, whose bounds and share are provisional. A
   different table can be passed in, or loaded from JSON with
   `bands_from_json`, without changing code.
2. **Exclusion.** A candidate closer than the exclusion radius (great-circle
   distance on the engine's 1737.4 km sphere) to any of the registry's sites is
   rejected and another is drawn. Every kept point records its nearest site
   and the distance to it.
3. **Spatially blocked dev split.** Each band has a few dev blocks: discs
   placed from the seed (`dev_block_layout`). Dev points are drawn inside the
   blocks; training points are drawn over the band, and a candidate within
   the dev buffer D of any block (of any band) is rejected. So every dev point
   lies at least D from every training point, and dev measures generalization
   to terrain the model has not trained on nearby. 15% of each band's points
   are dev, split evenly between its blocks.
4. **Area-uniform draws.** Training candidates are uniform in sin(latitude)
   and longitude over the band, which is uniform by area; dev candidates are
   uniform by area within their disc. Rejection keeps the rest uniform.
5. **Per-point parameters.** H and A0 are properties of the place, so they are
   drawn once per point; four lunation-long windows per point.
6. **Windows start at local midnight.** Each start is drawn uniformly, then
   moved to the first local midnight at the point at or after it (the Sun's
   hour angle at the point is 180 deg, from the engine's SPICE ephemeris), so
   the window's periodic wrap falls at night. A point's starts are kept in
   different lunations.
7. **Terrain source.** Each point's terrain stack comes from the vendored
   resolver (`lss.registry.terrain.resolve`) over the same layers the forcing
   uses (`lunar_thermal.forcing.TERRAIN_LAYERS`). This only labels the point;
   horizons are the dataset builder's job.
8. **Manifest.** One CSV row per point (`MANIFEST_FIELDS`), plus a JSON file of
   the configuration and the dev blocks. `write_manifest` re-checks the
   exclusion and the dev buffer before it writes anything.

A separate, analysis-only sampler (`sample_similarity_pairs`) supplies the
points of the horizon-similarity study (`scripts/horizon_similarity.py`):
ordinary points at least 50 km from every site, in anchor-partner pairs at set
separations. They are a different type (`SimilarityPoint`), carry
``analysis_only=True``, have no train/dev split, and `write_manifest` refuses
them. Nothing is placed at, or centred on, a site.

Randomness: every draw comes from one integer seed. Each band (and each dev
block) gets its own random streams, keyed by name and purpose (`_rng`). So the
same seed and configuration always give the same manifest, and changing one
band's count leaves every other band's points unchanged.

The held-out sites are only read for their coordinates. Nothing here computes a
horizon or a temperature anywhere.

Written with AI assistance (Claude Code).
"""

from __future__ import annotations

import argparse
import csv
import functools
import itertools
import json
import math
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from lss.registry.sites import load_sites
from lss.registry.terrain import TerrainStack, resolve
from lss.terrain.core import MOON_RADIUS_M
from lunar_thermal.forcing import TERRAIN_LAYERS

#: Version of this sampler and its manifest schema. Recorded on every row. Bump
#: it when a change would give a different manifest for the same seed and
#: configuration, or when the schema changes. Version 2: near-pole sub-band,
#: spatially blocked dev split, local-midnight window starts, two new columns.
SAMPLER_VERSION = "2"

#: Synodic month, s (29.530589 d): one lunation, the window length. The same
#: value as `scripts/illumination_point.py` and the test forcing.
SYNODIC_MONTH_S = 29.530589 * 86400.0

#: The part of the SPICE kernels' coverage that every window must end inside,
#: UTC. The kernels cover 1899-12-31T23:59:18Z to 2050-12-31T23:58:50Z
#: (`lss.ephem.core.coverage_utc`, measured from the kernels: 1900-01-01 to
#: 2051-01-01 TDB). These bounds sit just inside that span, so they can be
#: checked without the kernel files; `tests/test_sampling.py` checks them
#: against the kernels when the data is present.
KERNEL_COVERAGE_UTC = (
    datetime(1900, 1, 1, tzinfo=UTC),
    datetime(2050, 12, 31, tzinfo=UTC),
)

#: Mean rate at which the Sun's hour angle at a point grows, deg/s: 360 deg per
#: mean synodic month. Only a first guess for the local-midnight search; the
#: rate from the kernels stays within 0.6% of it.
HOUR_ANGLE_RATE_DEG_S = 360.0 / SYNODIC_MONTH_S

#: Upper bound on how far a window start moves to reach local midnight, s. A
#: start moves by less than one solar day at the point (29.53 d on average);
#: 31 d is a safe bound, used to check that windows end inside kernel coverage.
#: The sampler raises if a shift ever exceeds it.
MAX_MIDNIGHT_SHIFT_S = 31.0 * 86400.0

#: The registry's dataset id for the PGDA product 78 5 m site maps. Those tiles
#: lie on held-out sites, so a training, development or study point must never
#: resolve to one. A 50 km radius already keeps every point far from them; the
#: manifest writer checks it anyway, in case the radius is made much smaller.
SITE_TILE_DATASET_ID = "pgda_78_site_dems"

#: Extra margin added to the dev buffer when training candidates are tested
#: against the dev blocks, m, so rounding in the distances can never put a
#: training point a hair inside D of a dev point.
BUFFER_MARGIN_M = 1.0

SPLITS = ("train", "dev")
ANALYSIS_SPLIT = "analysis"


# --- Bands ----------------------------------------------------------------------


@dataclass(frozen=True)
class Band:
    """One latitude band of the sampling design.

    Attributes:
        name: Short identifier, used in point ids and as the key for the band's
            random streams. Must be unique within a table.
        lat_min_deg, lat_max_deg: Latitude range, degrees (planetocentric,
            south negative). Points fall in [lat_min_deg, lat_max_deg].
        share: Fraction of all points drawn from this band. A table's shares
            sum to 1.
        expected_terrain: Which DEM layers points in this band are expected to
            resolve to. Descriptive only: every point records its actual stack
            from the resolver.
        regime: Which held-out sites (if any) this band stands for. Descriptive.
        dev_blocks: How many separate dev blocks the band's dev points are
            drawn in (at least 1).
    """

    name: str
    lat_min_deg: float
    lat_max_deg: float
    share: float
    expected_terrain: str = ""
    regime: str = ""
    dev_blocks: int = 4


#: v1 band table (settled 2026-11-23), used by sampler version 1. Kept for
#: reference and comparisons; `BANDS_V2` is the default.
BANDS_V1: tuple[Band, ...] = (
    Band(
        "south_polar",
        -90.0,
        -80.0,
        0.50,
        "10 m polar map near field to 5 km where it holds the cap, else 80 m; "
        "240 m polar map far field",
        "the 17 south polar sites (PGDA tiles and Artemis III candidates, 83.6-89.8 S)",
    ),
    Band(
        "south_subpolar",
        -80.0,
        -74.0,
        0.10,
        "240 m polar map (80 m near field in the 80 m map's corners, to about 75.8 S)",
        "the transition between the polar maps and the mid-latitudes; no site",
    ),
    Band(
        "mid",
        -74.0,
        74.0,
        0.30,
        "LOLA LDEM_128 (237 m); 240 m polar map near field with an LDEM_128 far "
        "field where 400 km rays leave the 240 m map (about 60-74 S, and its "
        "corners to about 48.5 S)",
        "the six Apollo sites (9.0 S to 26.1 N), near and far side",
    ),
    Band(
        "north_polar",
        74.0,
        90.0,
        0.10,
        "LOLA LDEM_128 (237 m)",
        "high northern latitudes; no site",
    ),
)

#: v2 band table (decisions of 2026-11-24): the v1 table with the south polar
#: band split at 86 S into a near-pole sub-band and the rest. The sub-band's
#: bounds and both shares (0.05 and 0.45) are provisional, to be set with the
#: exclusion radius after review; changing them needs no code change.
BANDS_V2: tuple[Band, ...] = (
    Band(
        "south_near_pole",
        -90.0,
        -86.0,
        0.05,
        "10 m polar map near field to 5 km, 80 m and 240 m polar maps beyond",
        "the 7 held-out sites at 86.8-89.8 S; bounds and share provisional",
        dev_blocks=2,
    ),
    Band(
        "south_polar",
        -86.0,
        -80.0,
        0.45,
        "10 m polar map near field to 5 km where it holds the cap (all of 86-84 S, "
        "part of 84-80 S), else 80 m; 240 m polar map far field",
        "the 10 held-out sites at 83.6-86.0 S; share provisional",
    ),
    BANDS_V1[1],
    replace(BANDS_V1[2], dev_blocks=12),
    BANDS_V1[3],
)


def validate_bands(bands: Sequence[Band]) -> None:
    """Raise ValueError unless the table is usable.

    Names unique; latitudes inside [-90, 90] with min < max; bands don't
    overlap (they may leave gaps); every share positive; shares sum to 1; at
    least one dev block per band.
    """
    if not bands:
        raise ValueError("the band table is empty")
    names = [b.name for b in bands]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate band names: {names}")
    for b in bands:
        if not -90.0 <= b.lat_min_deg < b.lat_max_deg <= 90.0:
            raise ValueError(
                f"band {b.name}: latitudes must satisfy -90 <= min < max <= 90"
            )
        if not b.share > 0.0:
            raise ValueError(f"band {b.name}: share must be positive")
        if int(b.dev_blocks) != b.dev_blocks or b.dev_blocks < 1:
            raise ValueError(f"band {b.name}: dev_blocks must be a positive integer")
    ordered = sorted(bands, key=lambda b: b.lat_min_deg)
    for lo, hi in itertools.pairwise(ordered):
        if hi.lat_min_deg < lo.lat_max_deg:
            raise ValueError(f"bands {lo.name} and {hi.name} overlap")
    total = math.fsum(b.share for b in bands)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"band shares sum to {total}, not 1")


def bands_from_json(path: str | Path) -> tuple[Band, ...]:
    """Load a band table from JSON: a list of objects with `Band`'s fields.

    This is how the band table changes without a code change, for example::

        [{"name": "south_near_pole", "lat_min_deg": -90, "lat_max_deg": -86,
          "share": 0.05, "dev_blocks": 2}, ...]

    `expected_terrain`, `regime` and `dev_blocks` may be left out.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    bands = tuple(Band(**entry) for entry in raw)
    validate_bands(bands)
    return bands


def band_counts(n_points: int, bands: Sequence[Band]) -> dict[str, int]:
    """Points per band: each band's share of `n_points`, rounded so the counts
    sum to `n_points` exactly (largest remainder; ties go to the band listed
    first).

    The counts are fixed by the table rather than drawn, so the band shares in
    a manifest match the table to within one point.
    """
    validate_bands(bands)
    return dict(
        zip(
            (b.name for b in bands),
            _largest_remainder(n_points, [b.share for b in bands]),
            strict=True,
        )
    )


def _largest_remainder(n: int, weights: Sequence[float]) -> list[int]:
    """Split `n` into integers proportional to `weights` (summing to 1), each
    within one of its exact share; ties go to the earlier entry."""
    exact = [w * n for w in weights]
    counts = [math.floor(x) for x in exact]
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    return counts


# --- Held-out sites and distances on the sphere ----------------------------------


@dataclass(frozen=True)
class HeldOutSite:
    """One held-out site: id and location, read from the vendored registry."""

    id: str
    lat_deg: float
    lon_deg: float


def held_out_sites() -> tuple[HeldOutSite, ...]:
    """The held-out sites, read from the registry (`lss/registry/sites.yaml`).

    The registry is the only source: coordinates are never copied by hand. It
    holds the project's 23 sites; whatever it holds is what is excluded.
    """
    return tuple(
        HeldOutSite(s.id, float(s.location.lat), float(s.location.lon))
        for s in load_sites()
    )


def great_circle_distance_m(
    lat1_deg: ArrayLike,
    lon1_deg: ArrayLike,
    lat2_deg: ArrayLike,
    lon2_deg: ArrayLike,
    radius_m: float = MOON_RADIUS_M,
) -> NDArray[np.float64]:
    """Great-circle distance between points on a sphere, m (broadcasts).

    Haversine formula, which stays accurate for short distances (a few metres)
    where the plain spherical law of cosines loses precision. The default
    radius is the illumination engine's reference sphere, 1737.4 km.
    """
    p1, p2 = np.radians(lat1_deg), np.radians(lat2_deg)
    dlat = p2 - p1
    dlon = np.radians(np.asarray(lon2_deg, float) - np.asarray(lon1_deg, float))
    h = np.sin(dlat / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * radius_m * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def nearest_site(
    lat_deg: ArrayLike,
    lon_deg: ArrayLike,
    sites: Sequence[HeldOutSite],
    radius_m: float = MOON_RADIUS_M,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Distance to the nearest site, m, and that site's index in `sites`,
    for each point. With no sites, the distance is infinite and the index 0."""
    lat = np.atleast_1d(np.asarray(lat_deg, float))
    lon = np.atleast_1d(np.asarray(lon_deg, float))
    if not len(sites):
        return np.full(len(lat), np.inf), np.zeros(len(lat), np.intp)
    slat = np.array([s.lat_deg for s in sites])
    slon = np.array([s.lon_deg for s in sites])
    d = great_circle_distance_m(lat[:, None], lon[:, None], slat, slon, radius_m)
    idx = np.argmin(d, axis=1)
    return d[np.arange(len(lat)), idx], idx


def destination(
    lat_deg: float,
    lon_deg: float,
    bearing_deg: float,
    distance_m: float,
    radius_m: float = MOON_RADIUS_M,
) -> tuple[float, float]:
    """The point `distance_m` along a great circle from (lat, lon), starting at
    `bearing_deg` (clockwise from north). Longitude in [-180, 180)."""
    lat, lon = destination_arrays(lat_deg, lon_deg, bearing_deg, distance_m, radius_m)
    return float(lat), float(lon)


def destination_arrays(
    lat_deg: ArrayLike,
    lon_deg: ArrayLike,
    bearing_deg: ArrayLike,
    distance_m: ArrayLike,
    radius_m: float = MOON_RADIUS_M,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """`destination` for arrays (broadcasts): (lat, lon) in degrees."""
    p1, l1 = np.radians(lat_deg), np.radians(lon_deg)
    b = np.radians(bearing_deg)
    d = np.asarray(distance_m, float) / radius_m
    sin_p2 = np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b)
    p2 = np.arcsin(np.clip(sin_p2, -1.0, 1.0))
    l2 = l1 + np.arctan2(
        np.sin(b) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * sin_p2
    )
    return np.degrees(p2), _wrap_lon(np.degrees(l2))


def _wrap_lon(lon_deg):
    """Longitude in [-180, 180)."""
    return (lon_deg + 180.0) % 360.0 - 180.0


def band_area_m2(
    lat_min_deg: float, lat_max_deg: float, sphere_radius_m: float = MOON_RADIUS_M
) -> float:
    """Area of the sphere between two latitudes, m^2: 2 pi R^2 (sin max - sin min)."""
    s0, s1 = math.sin(math.radians(lat_min_deg)), math.sin(math.radians(lat_max_deg))
    return 2.0 * math.pi * sphere_radius_m**2 * (s1 - s0)


def cap_radius_m(area_m2: float, sphere_radius_m: float = MOON_RADIUS_M) -> float:
    """Great-circle radius of a spherical cap of the given area, m.

    Inverts A = 2 pi R^2 (1 - cos(r / R)) = 4 pi R^2 sin^2(r / 2R), in the
    sine form, which stays accurate for small caps.
    """
    x = math.sqrt(max(0.0, area_m2) / (4.0 * math.pi * sphere_radius_m**2))
    return 2.0 * sphere_radius_m * math.asin(min(1.0, x))


# --- Random streams and area-uniform draws ---------------------------------------


def _rng(seed: int, purpose: str, band: str = "") -> np.random.Generator:
    """An independent random stream for one purpose within one band (or block).

    The key is a CRC-32 of "purpose:band" (stable across runs and machines,
    unlike Python's `hash`), mixed into the seed by NumPy's SeedSequence. So
    each band's locations, parameters and windows come from their own
    streams, and changing one band's count or order never moves another's.
    """
    key = zlib.crc32(f"{purpose}:{band}".encode())
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(key,)))


def draw_area_uniform(
    rng: np.random.Generator, n: int, lat_min_deg: float, lat_max_deg: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """`n` points uniform by area between two latitudes: (lat, lon) in degrees.

    On a sphere the area between latitude phi and phi + dphi is proportional to
    cos(phi) dphi = d(sin phi). So sin(lat) uniform on [sin(min), sin(max)]
    and lon uniform on [-180, 180) is uniform by area. Drawing lat itself
    uniformly would crowd points towards the poles.

    Draws are taken from one (n, 2) block, row by row, so drawing in several
    batches gives the same points as one batch of the same total size.
    """
    u = rng.random((n, 2))
    s0, s1 = math.sin(math.radians(lat_min_deg)), math.sin(math.radians(lat_max_deg))
    lat = np.degrees(np.arcsin(np.clip(s0 + u[:, 0] * (s1 - s0), -1.0, 1.0)))
    lon = -180.0 + 360.0 * u[:, 1]
    return lat, lon


def draw_in_cap(
    rng: np.random.Generator,
    n: int,
    lat_deg: float,
    lon_deg: float,
    radius_m: float,
    sphere_radius_m: float = MOON_RADIUS_M,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """`n` points uniform by area in the disc (spherical cap) of great-circle
    radius `radius_m` around (lat, lon): (lat, lon) in degrees.

    The area within angle theta of the centre is proportional to
    1 - cos(theta), so cos(theta) uniform on [cos(r / R), 1] and a uniform
    bearing give an area-uniform draw. Row by row, as `draw_area_uniform`.
    """
    u = rng.random((n, 2))
    cos_t = 1.0 - u[:, 0] * (1.0 - math.cos(radius_m / sphere_radius_m))
    dist = np.arccos(np.clip(cos_t, -1.0, 1.0)) * sphere_radius_m
    return destination_arrays(lat_deg, lon_deg, 360.0 * u[:, 1], dist, sphere_radius_m)


# --- Local midnight ------------------------------------------------------------


def sun_hour_angle_deg(lon_deg: ArrayLike, et: ArrayLike) -> NDArray[np.float64]:
    """The Sun's hour angle at east longitude `lon_deg`, at ephemeris times
    `et` (TDB seconds past J2000), degrees in [0, 360) (broadcasts).

    0 at local noon (the Sun on the point's meridian, above it), 180 at local
    midnight; it grows by 360 deg per solar day at the point (29.53 d). It is
    the point's longitude minus the sub-solar longitude: the longitude of the
    Sun's direction from the Moon's centre in the engine's Moon-fixed frame
    (`lss.ephem.core.FRAME`), with the engine's aberration correction
    (`ABCORR`), from the engine's SPICE kernels. Seen from the point rather
    than the centre, the Sun's direction differs by at most 1737 km / 1 AU,
    0.0007 deg. Latitude does not enter: every point on a meridian has the
    same hour angle. Needs the kernels under LSS_DATA_DIR.
    """
    import spiceypy as sp

    from lss.ephem.core import ABCORR, FRAME, load_kernels

    load_kernels()
    lon, et = np.broadcast_arrays(np.asarray(lon_deg, float), np.asarray(et, float))
    flat = et.ravel()
    pos, _ = sp.spkpos("SUN", list(flat), FRAME, ABCORR, "MOON")
    pos = np.asarray(pos, float).reshape(-1, 3)
    sub = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])).reshape(et.shape)
    return (lon - sub) % 360.0


def next_local_midnight_et(
    lon_deg: ArrayLike, et_after: ArrayLike, tol_deg: float = 1e-7, max_iter: int = 20
) -> NDArray[np.float64]:
    """The first ephemeris time at or after each `et_after` at which the Sun's
    hour angle at `lon_deg` is 180 deg (local midnight), TDB seconds.

    Starts from the mean rate (`HOUR_ANGLE_RATE_DEG_S`) and refines by
    Newton steps at that rate. The true rate stays within 0.6% of the mean,
    so each step shrinks the error a hundredfold and the search never jumps
    to another midnight. A root that rounding puts a hair before `et_after`
    is clamped to `et_after`.
    """
    lon, et0 = np.broadcast_arrays(
        np.asarray(lon_deg, float), np.asarray(et_after, float)
    )
    t = et0 + ((180.0 - sun_hour_angle_deg(lon, et0)) % 360.0) / HOUR_ANGLE_RATE_DEG_S
    for _ in range(max_iter):
        err = (180.0 - sun_hour_angle_deg(lon, t) + 180.0) % 360.0 - 180.0
        t = t + err / HOUR_ANGLE_RATE_DEG_S
        if np.max(np.abs(err), initial=0.0) < tol_deg:
            break
    else:
        raise RuntimeError("local-midnight search did not converge")
    return np.maximum(t, et0)


#: Moves window starts to local midnight: (lon of each point, shape (n,);
#: drawn starts as whole seconds after t0, shape (n, m); t0) -> aligned starts,
#: whole seconds after t0, shape (n, m). `align_to_local_midnight` is the one
#: the sampler uses; tests without the kernels pass a stand-in.
WindowAligner = Callable[[NDArray[np.float64], NDArray[np.int64], datetime], NDArray]


def align_to_local_midnight(
    lon_deg: NDArray[np.float64], offsets_s: NDArray[np.int64], t0: datetime
) -> NDArray[np.int64]:
    """Move each drawn start to the first local midnight at its point at or
    after it (`next_local_midnight_et`), in whole seconds after `t0`.

    The shift is measured in ephemeris seconds and rounded to the nearest
    second (an hour-angle error of at most 0.00007 deg). UTC and ephemeris
    time advance together over a shift (under 31 days) unless a leap second
    falls inside it; the leap-second kernel (naif0012) has none after 2017.
    Needs the kernels.
    """
    from lss.ephem.core import utc_to_et

    offsets = np.asarray(offsets_s, np.int64)
    lon = np.broadcast_to(np.asarray(lon_deg, float)[:, None], offsets.shape)
    et = utc_to_et([t0 + timedelta(seconds=int(s)) for s in offsets.ravel()])
    et = et.reshape(offsets.shape)
    shift = np.rint(next_local_midnight_et(lon, et) - et).astype(np.int64)
    return offsets + shift


# --- Configuration ---------------------------------------------------------------


@dataclass(frozen=True)
class SamplingConfig:
    """Everything that determines a manifest, besides the registry's sites.

    Attributes:
        n_points: Training plus development points, all bands.
        seed: The integer every random draw derives from.
        bands: The band table.
        exclusion_radius_m: A candidate closer than this to any held-out site
            is rejected. An instrument: 50 km is the starting value, to be set
            after the horizon-similarity study is reviewed.
        dev_fraction: Share of each band's points assigned to dev.
        dev_buffer_m: D: every dev point lies at least this far from every
            training point. ``None`` (default): the exclusion radius.
        h_range_m: H (regolith scale height) is uniform on this range, m.
        albedo_range: A0 (normal bolometric albedo) is uniform on this range.
        n_windows: Window starts per point.
        window_start_min, window_start_end: Starts are first drawn uniformly
            over whole seconds in [min, end), then moved forward to local
            midnight (by less than 31 days). The default end,
            2046-01-01T00:00Z, makes 2045-12-31 the last drawn date.
        window_length_s: Length of each window, s (one lunation). Used to
            check that every window ends inside the kernels' coverage.
    """

    n_points: int = 6000
    seed: int = 0
    bands: tuple[Band, ...] = BANDS_V2
    exclusion_radius_m: float = 50_000.0
    dev_fraction: float = 0.15
    dev_buffer_m: float | None = None
    h_range_m: tuple[float, float] = (0.02, 0.12)
    albedo_range: tuple[float, float] = (0.05, 0.25)
    n_windows: int = 4
    window_start_min: datetime = datetime(2025, 1, 1, tzinfo=UTC)
    window_start_end: datetime = datetime(2046, 1, 1, tzinfo=UTC)
    window_length_s: float = SYNODIC_MONTH_S

    @property
    def buffer_m(self) -> float:
        """D, the dev buffer in use, m."""
        return (
            self.exclusion_radius_m if self.dev_buffer_m is None else self.dev_buffer_m
        )

    def validate(self) -> None:
        """Raise ValueError if the configuration can't give a valid manifest."""
        validate_bands(self.bands)
        if self.n_points < 1:
            raise ValueError("n_points must be at least 1")
        if not self.exclusion_radius_m >= 0.0:
            raise ValueError("exclusion_radius_m must be non-negative")
        if not 0.0 <= self.dev_fraction <= 1.0:
            raise ValueError("dev_fraction must be in [0, 1]")
        if not self.buffer_m >= 0.0:
            raise ValueError("dev_buffer_m must be non-negative")
        for name, (lo, hi) in (
            ("h_range_m", self.h_range_m),
            ("albedo_range", self.albedo_range),
        ):
            if not 0.0 < lo < hi:
                raise ValueError(f"{name} must satisfy 0 < low < high")
        if self.n_windows < 1:
            raise ValueError("n_windows must be at least 1")
        lo, hi = KERNEL_COVERAGE_UTC
        last_end = self.window_start_end + timedelta(
            seconds=MAX_MIDNIGHT_SHIFT_S + self.window_length_s
        )
        if self.window_start_min < lo or last_end > hi:
            raise ValueError(
                f"windows must lie inside kernel coverage {lo:%Y-%m-%d} to {hi:%Y-%m-%d}; "
                f"the latest window could end at {last_end:%Y-%m-%d}"
            )
        if self.window_start_end <= self.window_start_min:
            raise ValueError("window_start_end must be after window_start_min")

    def to_json_dict(self) -> dict:
        """The configuration as plain JSON values (for the manifest's config file)."""
        d = asdict(self)
        d["bands"] = [asdict(b) for b in self.bands]
        d["dev_buffer_m"] = self.buffer_m
        d["window_start_min"] = _iso(self.window_start_min)
        d["window_start_end"] = _iso(self.window_start_end)
        d["window_alignment"] = (
            "drawn start moved to the first local midnight at the point at or after "
            "it (Sun hour angle 180 deg, engine SPICE kernels); a point's starts in "
            "different lunations"
        )
        return d


# --- Dev blocks ------------------------------------------------------------------


@dataclass(frozen=True)
class DevBlock:
    """One dev block: a disc of the sphere whose points are all dev.

    Attributes:
        block_id: ``"<band>-b<k>"``.
        band: The band whose dev points it holds.
        lat_deg, lon_deg: Centre.
        radius_m: Great-circle radius, m.
    """

    block_id: str
    band: str
    lat_deg: float
    lon_deg: float
    radius_m: float


@functools.lru_cache(maxsize=256)
def _excluded_fraction(
    lat_min: float, lat_max: float, radius_m: float, sites: tuple[HeldOutSite, ...]
) -> float:
    return excluded_area(lat_min, lat_max, radius_m, sites)[1]


def dev_block_layout(
    config: SamplingConfig, sites: Sequence[HeldOutSite] | None = None
) -> tuple[DevBlock, ...]:
    """The dev blocks of every band, from the seed and the configuration.

    Each band gets ``band.dev_blocks`` discs of equal radius rho, sized so
    their total area is the dev fraction of the band's area outside the
    exclusion circles: ``K * cap(rho) = dev_fraction * usable area``. Centres
    are drawn area-uniform from the band's own stream and accepted in order
    if (a) the whole disc lies within the band's latitudes (a band reaching a
    pole allows a disc over the pole), (b) the centre lies outside every
    exclusion circle, and (c) the centre is at least ``2 rho + D`` from every
    centre already accepted in the band, so the band's blocks are separate,
    with a gap of at least D between them.

    The layout depends on the seed, the band table, the exclusion radius, the
    dev fraction and D, never on point counts. With a dev fraction of 0 there
    are no blocks.

    Raises:
        ValueError: A band is too narrow for its discs, or its blocks can't be
            placed (the band is too small or too excluded for them).
    """
    sites = tuple(sites) if sites is not None else held_out_sites()
    if config.dev_fraction == 0.0:
        return ()
    buffer = config.buffer_m
    out: list[DevBlock] = []
    for band in config.bands:
        frac = _excluded_fraction(
            band.lat_min_deg, band.lat_max_deg, config.exclusion_radius_m, sites
        )
        usable = band_area_m2(band.lat_min_deg, band.lat_max_deg) * (1.0 - frac)
        k_blocks = int(band.dev_blocks)
        rho = cap_radius_m(config.dev_fraction * usable / k_blocks)
        rho_deg = math.degrees(rho / MOON_RADIUS_M)
        lo = (
            band.lat_min_deg
            if band.lat_min_deg <= -90.0
            else band.lat_min_deg + rho_deg
        )
        hi = (
            band.lat_max_deg if band.lat_max_deg >= 90.0 else band.lat_max_deg - rho_deg
        )
        if not lo < hi:
            raise ValueError(
                f"band {band.name}: too narrow for dev blocks of radius {rho / 1e3:.1f} km"
            )
        rng = _rng(config.seed, "dev_blocks", band.name)
        min_sep = 2.0 * rho + buffer
        clat: list[float] = []
        clon: list[float] = []
        drawn = 0
        while len(clat) < k_blocks:
            if drawn >= 100_000:
                raise ValueError(
                    f"band {band.name}: placed only {len(clat)} of {k_blocks} dev "
                    f"blocks (radius {rho / 1e3:.1f} km, gap {buffer / 1e3:.1f} km) "
                    f"after {drawn} candidates"
                )
            lat, lon = draw_area_uniform(rng, 256, lo, hi)
            d, _ = nearest_site(lat, lon, sites)
            for k in range(len(lat)):
                drawn += 1
                if d[k] < config.exclusion_radius_m:
                    continue
                if clat and great_circle_distance_m(
                    lat[k], lon[k], clat, clon
                ).min() < (min_sep):
                    continue
                clat.append(float(lat[k]))
                clon.append(float(lon[k]))
                if len(clat) == k_blocks:
                    break
        out += [
            DevBlock(f"{band.name}-b{j}", band.name, la, lo_, rho)
            for j, (la, lo_) in enumerate(zip(clat, clon, strict=True))
        ]
    return tuple(out)


# --- Manifest rows ---------------------------------------------------------------


@dataclass(frozen=True)
class ManifestRow:
    """One training or development point: one row of the sampling manifest.

    `MANIFEST_FIELDS` lists the columns, in this order, with units.
    """

    point_id: str
    lat_deg: float
    lon_deg: float
    band: str
    split: str  # "train" or "dev"
    H_m: float
    albedo_A0: float
    window_starts_utc: tuple[str, ...]  # ISO 8601, "YYYY-MM-DDTHH:MM:SSZ", ascending
    nearest_site_id: str
    nearest_site_distance_m: float
    exclusion_radius_m: float
    terrain_summary: str
    terrain_layers: str  # JSON list of the resolver's layers (see `_terrain_columns`)
    seed: int
    sampler_version: str
    analysis_only: bool = False
    dev_block: str = ""  # the dev block a dev point lies in; "" for training points
    dev_buffer_m: float = (
        0.0  # D: least distance from a dev point to any training point
    )

    def window_start_datetimes(self) -> tuple[datetime, ...]:
        """The window starts as timezone-aware UTC datetimes."""
        return tuple(_parse_iso(s) for s in self.window_starts_utc)


#: Manifest columns, in order: (name, type and units). This is the schema the
#: dataset builder reads; `read_manifest` checks a file's header against it.
#: Version 2 appends `dev_block` and `dev_buffer_m`; every v1 column is
#: unchanged and in its v1 position.
MANIFEST_SCHEMA: tuple[tuple[str, str], ...] = (
    ("point_id", "str: '<band>-<5-digit index>', unique"),
    ("lat_deg", "float: planetocentric latitude, degrees, south negative"),
    ("lon_deg", "float: east longitude, degrees, [-180, 180)"),
    ("band", "str: band name from the band table"),
    ("split", "str: 'train' or 'dev'"),
    ("H_m", "float: regolith scale height H, m"),
    ("albedo_A0", "float: normal bolometric albedo A0"),
    (
        "window_starts_utc",
        (
            "str: window starts, ISO 8601 UTC, ';'-separated, ascending; each at local "
            "midnight at the point (sampler version 2)"
        ),
    ),
    ("nearest_site_id", "str: registry id of the nearest held-out site"),
    ("nearest_site_distance_m", "float: great-circle distance to it, m"),
    ("exclusion_radius_m", "float: the exclusion radius the point was drawn with, m"),
    ("terrain_summary", "str: the resolver's fidelity summary (near and far field)"),
    (
        "terrain_layers",
        (
            "str: JSON list of {dataset_id, label, role, resolution_m, min_range_m, "
            "max_range_m}, finest first"
        ),
    ),
    ("seed", "int: the seed the manifest was drawn from"),
    ("sampler_version", "str: SAMPLER_VERSION"),
    ("analysis_only", "bool: always 'false' in this manifest"),
    (
        "dev_block",
        (
            "str: for a dev point, the id of the dev block it lies in ('<band>-b<k>'; "
            "centres and radii in the config JSON); empty for a training point"
        ),
    ),
    (
        "dev_buffer_m",
        "float: D, m; every dev point lies at least D from every training point",
    ),
)
MANIFEST_FIELDS: tuple[str, ...] = tuple(name for name, _ in MANIFEST_SCHEMA)


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _terrain_columns(stack: TerrainStack) -> tuple[str, str]:
    """(summary, layers JSON) for a resolved terrain stack.

    The summary is the resolver's own fidelity text, e.g. "80 m polar map near
    field, 240 m polar map far field". The JSON keeps the whole stack: each
    layer's dataset, role and the ray range it is used over, so a point whose
    rays leave the 240 m map shows exactly where LDEM_128 takes over.
    """
    if not stack.supported:
        return f"unsupported: {stack.reason or 'no layer covers the point'}", "[]"
    layers = [
        {
            "dataset_id": sl.spec.dataset_id,
            "label": sl.spec.label,
            "role": sl.role,
            "resolution_m": sl.spec.resolution_m,
            "min_range_m": sl.min_range_m,
            "max_range_m": sl.max_range_m,
        }
        for sl in stack.layers
    ]
    fidelity = stack.fidelity()
    summary = fidelity.summary if fidelity is not None else ""
    return summary, json.dumps(layers, separators=(",", ":"))


def terrain_dataset_ids(terrain_layers: str) -> tuple[str, ...]:
    """The dataset ids in a row's `terrain_layers` JSON, finest first."""
    return tuple(layer["dataset_id"] for layer in json.loads(terrain_layers))


# --- Training and development sampling --------------------------------------------


@dataclass(frozen=True)
class BandStats:
    """What it took to fill one band.

    Attributes:
        band: Band name.
        n_points: Points kept (training plus dev).
        n_dev: Dev points among them.
        n_drawn: Training candidates drawn (kept plus rejected, up to and
            including the last kept one).
        n_rejected_sites: Training candidates rejected by the exclusion radius.
        n_rejected_buffer: Training candidates outside every exclusion circle
            but within the dev buffer of a dev block.
        n_dev_drawn: Dev candidates drawn inside the band's blocks.
        n_dev_rejected: Dev candidates rejected by the exclusion radius.
    """

    band: str
    n_points: int
    n_dev: int = 0
    n_drawn: int = 0
    n_rejected_sites: int = 0
    n_rejected_buffer: int = 0
    n_dev_drawn: int = 0
    n_dev_rejected: int = 0

    @property
    def n_rejected(self) -> int:
        """Training candidates rejected for either reason."""
        return self.n_rejected_sites + self.n_rejected_buffer


@dataclass(frozen=True)
class SampleResult:
    """A training/development draw: the manifest rows, per-band statistics, the
    dev blocks, and how the windows were placed.

    `window_stats` holds ``max_shift_s`` (the largest move of a drawn start to
    local midnight, s) and ``rows_redrawn`` (points whose starts were drawn
    again because two fell in the same lunation).
    """

    config: SamplingConfig
    rows: tuple[ManifestRow, ...]
    band_stats: tuple[BandStats, ...]
    site_ids: tuple[str, ...] = field(default=())
    dev_blocks: tuple[DevBlock, ...] = field(default=())
    window_stats: dict = field(default_factory=dict)


def _draw_training(
    band: Band,
    n: int,
    sites: Sequence[HeldOutSite],
    config: SamplingConfig,
    blocks: Sequence[DevBlock],
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, int, int]]:
    """Rejection sampling of one band's training points.

    Draws area-uniform candidates in order from the band's location stream
    and keeps the first `n` that are at least the exclusion radius from every
    site and at least ``rho + D`` (plus `BUFFER_MARGIN_M`) from the centre of
    every dev block, of every band. A dev point lies within rho of its
    block's centre, so by the triangle inequality every kept point is at
    least D from every dev point. Kept points are uniform by area over the
    band minus the circles and the buffered blocks. Returns (lat, lon,
    (drawn, rejected by sites, rejected by the buffer)).
    """
    rng = _rng(config.seed, "location", band.name)
    blat = np.array([b.lat_deg for b in blocks])
    blon = np.array([b.lon_deg for b in blocks])
    reach = np.array([b.radius_m for b in blocks]) + config.buffer_m + BUFFER_MARGIN_M
    lats, lons = [], []
    kept = drawn = rej_sites = rej_buffer = 0
    max_drawn = 1000 * n + 100_000  # a band almost wholly excluded
    while kept < n:
        need = n - kept
        batch = max(256, 2 * need)
        lat, lon = draw_area_uniform(rng, batch, band.lat_min_deg, band.lat_max_deg)
        d, _ = nearest_site(lat, lon, sites)
        near_site = d < config.exclusion_radius_m
        if len(blocks):
            dc = great_circle_distance_m(lat[:, None], lon[:, None], blat, blon)
            in_buffer = ~near_site & (dc < reach).any(axis=1)
        else:
            in_buffer = np.zeros(batch, bool)
        take = np.flatnonzero(~near_site & ~in_buffer)[:need]
        used = int(take[-1]) + 1 if len(take) == need else batch
        drawn += used
        rej_sites += int(near_site[:used].sum())
        rej_buffer += int(in_buffer[:used].sum())
        lats.append(lat[take])
        lons.append(lon[take])
        kept += len(take)
        if kept < n and drawn > max_drawn:
            raise RuntimeError(
                f"band {band.name}: only {kept} of {n} training points found after "
                f"{drawn} draws; the exclusion circles and dev buffers cover almost all of it"
            )
    lat_out = np.concatenate(lats) if lats else np.empty(0)
    lon_out = np.concatenate(lons) if lons else np.empty(0)
    return lat_out, lon_out, (drawn, rej_sites, rej_buffer)


def _draw_dev(
    band: Band,
    n_dev: int,
    sites: Sequence[HeldOutSite],
    config: SamplingConfig,
    blocks: Sequence[DevBlock],
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str], tuple[int, int]]:
    """One band's dev points, inside its blocks.

    The `n_dev` points are split between the band's blocks as evenly as
    possible (earlier blocks take the remainder), so every block holds dev
    points once there are at least as many as blocks. Within a block,
    candidates are area-uniform in the disc (`draw_in_cap`, from the block's
    own stream) and kept if outside every exclusion circle and inside the
    band's latitudes. Returns (lat, lon, block ids, (drawn, rejected)).
    """
    own = [b for b in blocks if b.band == band.name]
    if n_dev and not own:
        raise ValueError(f"band {band.name} has dev points but no dev blocks")
    counts = _largest_remainder(n_dev, [1.0 / len(own)] * len(own)) if own else []
    lats, lons, ids = [], [], []
    drawn = rejected = 0
    for blk, c in zip(own, counts, strict=True):
        if c == 0:
            continue
        rng = _rng(config.seed, "dev_location", blk.block_id)
        kept = 0
        while kept < c:
            need = c - kept
            batch = max(64, 2 * need)
            lat, lon = draw_in_cap(rng, batch, blk.lat_deg, blk.lon_deg, blk.radius_m)
            d, _ = nearest_site(lat, lon, sites)
            in_band = (lat >= band.lat_min_deg) & (lat <= band.lat_max_deg)
            ok = (d >= config.exclusion_radius_m) & in_band
            take = np.flatnonzero(ok)[:need]
            used = int(take[-1]) + 1 if len(take) == need else batch
            drawn += used
            rejected += used - len(take)
            lats.append(lat[take])
            lons.append(lon[take])
            ids += [blk.block_id] * len(take)
            kept += len(take)
            if kept < c and drawn > 1000 * n_dev + 100_000:
                raise RuntimeError(
                    f"dev block {blk.block_id}: only {kept} of {c} points found; "
                    "the exclusion circles cover almost all of it"
                )
    lat_out = np.concatenate(lats) if lats else np.empty(0)
    lon_out = np.concatenate(lons) if lons else np.empty(0)
    return lat_out, lon_out, ids, (drawn, rejected)


def _draw_windows(
    band: Band,
    lon: NDArray[np.float64],
    config: SamplingConfig,
    align: WindowAligner,
) -> tuple[NDArray[np.int64], int, int]:
    """Window starts for one band's points, whole seconds after
    ``window_start_min``, ascending per point, each at local midnight.

    Starts are drawn uniformly over [start_min, start_end), then moved by
    `align`. If two of a point's starts land on the same midnight (two draws
    in one lunation, which would make two identical samples), all of that
    point's starts are drawn again from the band's stream, until every point's
    starts are in different lunations. Returns (starts, largest shift in s,
    points redrawn).
    """
    n, m = len(lon), config.n_windows
    span_s = int((config.window_start_end - config.window_start_min).total_seconds())
    rng = _rng(config.seed, "windows", band.name)
    drawn = rng.integers(0, span_s, (n, m))
    starts = np.asarray(align(lon, drawn, config.window_start_min), np.int64)
    max_shift = int((starts - drawn).max(initial=0))
    min_shift = int((starts - drawn).min(initial=0))
    redrawn = 0
    while True:
        s = np.sort(starts, axis=1)
        dup = np.flatnonzero((np.diff(s, axis=1) < SYNODIC_MONTH_S / 2.0).any(axis=1))
        if not len(dup):
            break
        redrawn += len(dup)
        again = rng.integers(0, span_s, (len(dup), m))
        new = np.asarray(align(lon[dup], again, config.window_start_min), np.int64)
        max_shift = max(max_shift, int((new - again).max()))
        min_shift = min(min_shift, int((new - again).min()))
        starts[dup] = new
    if min_shift < 0 or max_shift > MAX_MIDNIGHT_SHIFT_S:
        raise RuntimeError(
            f"a window start moved by {min_shift} to {max_shift} s, outside "
            f"[0, {MAX_MIDNIGHT_SHIFT_S:.0f}] s"
        )
    starts.sort(axis=1)
    return starts, max_shift, redrawn


def sample_training_points(
    config: SamplingConfig | None = None,
    sites: Sequence[HeldOutSite] | None = None,
    align_windows: WindowAligner | None = None,
) -> SampleResult:
    """Draw the training and development points.

    Args:
        config: The sampling configuration (default: `SamplingConfig()`, the v2
            design with seed 0).
        sites: The sites to exclude around. Default and normal use: the
            registry's held-out sites (`held_out_sites`). Tests pass their own.
        align_windows: Moves drawn window starts to local midnight. Default
            and normal use: `align_to_local_midnight`, from the engine's SPICE
            kernels. Tests that run without the kernels pass a stand-in; it
            changes only the window starts, never the points.

    Returns:
        The manifest rows, band by band in table order, per-band counts of
        candidates drawn and rejected, the dev blocks and window statistics.
        Within a band, training and dev points are interleaved by a seeded
        permutation, so a point's id says nothing about its split.
    """
    config = config or SamplingConfig()
    config.validate()
    sites = tuple(sites) if sites is not None else held_out_sites()
    align = align_windows or align_to_local_midnight
    counts = band_counts(config.n_points, config.bands)
    blocks = dev_block_layout(config, sites)

    rows: list[ManifestRow] = []
    stats: list[BandStats] = []
    max_shift = redrawn = 0
    for band in config.bands:
        n = counts[band.name]
        if n == 0:
            stats.append(BandStats(band.name, 0))
            continue
        n_dev = _round_half_up(config.dev_fraction * n)
        tlat, tlon, (drawn, rej_s, rej_b) = _draw_training(
            band, n - n_dev, sites, config, blocks
        )
        dlat, dlon, dids, (ddrawn, drej) = _draw_dev(band, n_dev, sites, config, blocks)
        stats.append(BandStats(band.name, n, n_dev, drawn, rej_s, rej_b, ddrawn, drej))

        # Interleave training and dev points by a seeded permutation; point k
        # of the band is the k-th entry after it.
        order = _rng(config.seed, "order", band.name).permutation(n)
        lat = np.concatenate([tlat, dlat])[order]
        lon = np.concatenate([tlon, dlon])[order]
        block_of = np.array([""] * (n - n_dev) + dids, dtype=object)[order]
        dist, idx = nearest_site(lat, lon, sites)

        # Place properties: one H and one A0 per point.
        prng = _rng(config.seed, "params", band.name)
        h = prng.uniform(*config.h_range_m, n)
        a0 = prng.uniform(*config.albedo_range, n)

        starts, shift, again = _draw_windows(band, lon, config, align)
        max_shift, redrawn = max(max_shift, shift), redrawn + again

        for k in range(n):
            stack = resolve(float(lat[k]), float(lon[k]), layers=TERRAIN_LAYERS)
            summary, layers = _terrain_columns(stack)
            rows.append(
                ManifestRow(
                    point_id=f"{band.name}-{k:05d}",
                    lat_deg=float(lat[k]),
                    lon_deg=float(lon[k]),
                    band=band.name,
                    split="dev" if block_of[k] else "train",
                    H_m=float(h[k]),
                    albedo_A0=float(a0[k]),
                    window_starts_utc=tuple(
                        _iso(config.window_start_min + timedelta(seconds=int(s)))
                        for s in starts[k]
                    ),
                    nearest_site_id=sites[int(idx[k])].id if sites else "",
                    nearest_site_distance_m=float(dist[k]),
                    exclusion_radius_m=float(config.exclusion_radius_m),
                    terrain_summary=summary,
                    terrain_layers=layers,
                    seed=config.seed,
                    sampler_version=SAMPLER_VERSION,
                    dev_block=str(block_of[k]),
                    dev_buffer_m=float(config.buffer_m),
                )
            )
    return SampleResult(
        config,
        tuple(rows),
        tuple(stats),
        tuple(s.id for s in sites),
        blocks,
        {"max_shift_s": max_shift, "rows_redrawn": redrawn},
    )


def _round_half_up(x: float) -> int:
    return math.floor(x + 0.5)


# --- Analysis-only points for the horizon-similarity study -------------------------

#: Default anchor-partner separations of the horizon-similarity study, m.
DEFAULT_SEPARATIONS_M: tuple[float, ...] = (
    1e3,
    2e3,
    5e3,
    10e3,
    20e3,
    35e3,
    50e3,
    75e3,
    100e3,
    150e3,
    200e3,
)


@dataclass(frozen=True)
class SimilarityPoint:
    """An anchor or partner point of the horizon-similarity study.

    Never a training or development point: its split is "analysis", it carries
    ``analysis_only=True``, and `write_manifest` refuses it by type. It has no
    H, A0 or windows; the study sets those itself.

    Attributes:
        point_id: ``"sim-<band>-a<NN>"`` for an anchor, with ``"-<sep>km"``
            appended for a partner.
        band: The band the anchor was drawn in. A partner can lie outside it.
        anchor_id: The anchor's point id (its own id for an anchor).
        role: ``"anchor"`` or ``"partner"``.
        separation_m: Great-circle distance from the anchor, m (0 for an anchor).
        bearing_deg: Bearing from the anchor, clockwise from north (NaN for an
            anchor).
    """

    point_id: str
    band: str
    anchor_id: str
    role: str
    separation_m: float
    bearing_deg: float
    lat_deg: float
    lon_deg: float
    nearest_site_id: str
    nearest_site_distance_m: float
    terrain_summary: str
    terrain_layers: str
    seed: int
    sampler_version: str
    split: str = ANALYSIS_SPLIT
    analysis_only: bool = True


#: Columns of the similarity-study points CSV, in order.
SIMILARITY_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(SimilarityPoint))


def sample_similarity_pairs(
    bands: Sequence[Band] = BANDS_V2,
    n_anchors: int = 30,
    separations_m: Sequence[float] = DEFAULT_SEPARATIONS_M,
    seed: int = 0,
    min_site_distance_m: float = 50_000.0,
    sites: Sequence[HeldOutSite] | None = None,
    max_bearing_tries: int = 200,
) -> tuple[SimilarityPoint, ...]:
    """Anchor points and their partners for the horizon-similarity study.

    In each band, `n_anchors` anchors, area-uniform in the band. Each anchor
    gets one partner at each separation in `separations_m`, on a random
    bearing. Every anchor and partner lies at least `min_site_distance_m`
    from every site and has no 5 m site tile in its terrain stack (resolved
    over `TERRAIN_LAYERS`): a partner that fails gets a new bearing, and an
    anchor whose partner fails `max_bearing_tries` bearings is dropped and
    another anchor drawn. Partners can fall outside the anchor's band (in the
    90-86 S cap, which is 121 km across in radius, the far ones must).

    These are ordinary points: none is placed at, or relative to, a site.
    Anchors come from each band's own stream ("similarity_anchor") and
    bearings from another ("similarity_bearing"), so the result depends only
    on the seed and the arguments.
    """
    if n_anchors < 1:
        raise ValueError("n_anchors must be at least 1")
    if not separations_m or min(separations_m) <= 0.0:
        raise ValueError("separations must be positive")
    validate_bands(bands)
    sites = tuple(sites) if sites is not None else held_out_sites()

    def check(lat: float, lon: float):
        d, i = nearest_site(lat, lon, sites)
        if d[0] < min_site_distance_m:
            return None
        stack = resolve(lat, lon, layers=TERRAIN_LAYERS)
        summary, layers = _terrain_columns(stack)
        if not stack.supported or SITE_TILE_DATASET_ID in terrain_dataset_ids(layers):
            return None
        return float(d[0]), sites[int(i[0])].id if sites else "", summary, layers

    out: list[SimilarityPoint] = []
    for band in bands:
        arng = _rng(seed, "similarity_anchor", band.name)
        brng = _rng(seed, "similarity_bearing", band.name)
        n_kept = 0
        n_tried = 0
        while n_kept < n_anchors:
            n_tried += 1
            if n_tried > 1000 * n_anchors:
                raise RuntimeError(
                    f"band {band.name}: could not place {n_anchors} anchors"
                )
            alat, alon = draw_area_uniform(arng, 1, band.lat_min_deg, band.lat_max_deg)
            alat, alon = float(alat[0]), float(alon[0])
            a = check(alat, alon)
            if a is None:
                continue
            anchor_id = f"sim-{band.name}-a{n_kept:02d}"
            group = [
                _similarity_point(
                    anchor_id,
                    band.name,
                    anchor_id,
                    "anchor",
                    0.0,
                    math.nan,
                    alat,
                    alon,
                    a,
                    seed,
                )
            ]
            for sep in separations_m:
                for _ in range(max_bearing_tries):
                    bearing = float(brng.uniform(0.0, 360.0))
                    plat, plon = destination(alat, alon, bearing, float(sep))
                    p = check(plat, plon)
                    if p is not None:
                        group.append(
                            _similarity_point(
                                f"{anchor_id}-{sep / 1000:g}km",
                                band.name,
                                anchor_id,
                                "partner",
                                float(sep),
                                bearing,
                                plat,
                                plon,
                                p,
                                seed,
                            )
                        )
                        break
                else:
                    group = []  # no acceptable bearing: drop this anchor
                    break
            if group:
                out += group
                n_kept += 1
    return tuple(out)


def _similarity_point(
    point_id: str,
    band: str,
    anchor_id: str,
    role: str,
    separation_m: float,
    bearing_deg: float,
    lat: float,
    lon: float,
    checked: tuple[float, str, str, str],
    seed: int,
) -> SimilarityPoint:
    """A `SimilarityPoint` from a location and its checks: (nearest-site
    distance, nearest-site id, terrain summary, terrain layers JSON)."""
    dist, site_id, summary, layers = checked
    return SimilarityPoint(
        point_id=point_id,
        band=band,
        anchor_id=anchor_id,
        role=role,
        separation_m=separation_m,
        bearing_deg=bearing_deg,
        lat_deg=lat,
        lon_deg=lon,
        nearest_site_id=site_id,
        nearest_site_distance_m=dist,
        terrain_summary=summary,
        terrain_layers=layers,
        seed=seed,
        sampler_version=SAMPLER_VERSION,
    )


def write_similarity_points(
    points: Iterable[SimilarityPoint], path: str | Path
) -> Path:
    """Write the similarity-study points as CSV (`SIMILARITY_FIELDS`).

    Accepts only `SimilarityPoint`s, so a training row can't be mixed in either.
    """
    points = tuple(points)
    for p in points:
        if not isinstance(p, SimilarityPoint) or not p.analysis_only:
            raise TypeError(f"not a similarity-study point: {type(p).__name__}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(SIMILARITY_FIELDS)
        for p in points:
            w.writerow(_format(getattr(p, name)) for name in SIMILARITY_FIELDS)
    return path


# --- Manifest writing and reading ------------------------------------------------


def _format(value: object) -> str:
    """CSV cell text: floats as the shortest string that reads back exactly."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, tuple):
        return ";".join(value)
    return str(value)


def min_distance_to_m(
    lat_deg: ArrayLike,
    lon_deg: ArrayLike,
    to_lat_deg: ArrayLike,
    to_lon_deg: ArrayLike,
    chunk: int = 256,
) -> NDArray[np.float64]:
    """For each point, the great-circle distance to the nearest of the `to`
    points, m (infinite if there are none). Computed in chunks to bound memory."""
    lat = np.atleast_1d(np.asarray(lat_deg, float))
    lon = np.atleast_1d(np.asarray(lon_deg, float))
    tlat = np.asarray(to_lat_deg, float)
    tlon = np.asarray(to_lon_deg, float)
    out = np.full(len(lat), np.inf)
    if not tlat.size:
        return out
    for i in range(0, len(lat), chunk):
        d = great_circle_distance_m(
            lat[i : i + chunk, None], lon[i : i + chunk, None], tlat, tlon
        )
        out[i : i + chunk] = d.min(axis=1)
    return out


def check_rows(
    rows: Iterable[object], sites: Sequence[HeldOutSite] | None = None
) -> tuple[ManifestRow, ...]:
    """The leakage checks `write_manifest` runs; raises on the first failure.

    Every row must be a `ManifestRow` (a `SimilarityPoint` is refused by type),
    not analysis-only, in train or dev, with a unique id. Its distance to every
    held-out site is recomputed from the registry, not taken from the row, and
    must be at least the row's exclusion radius. Its terrain stack must not use
    a 5 m site map (`SITE_TILE_DATASET_ID`), which lies on a held-out site.
    Every dev row's distance to every training row is recomputed too, and must
    be at least the dev row's `dev_buffer_m`.
    """
    sites = tuple(sites) if sites is not None else held_out_sites()
    rows = tuple(rows)
    seen: set[str] = set()
    for r in rows:
        if not isinstance(r, ManifestRow):
            raise TypeError(f"not a training/development row: {type(r).__name__}")
        if r.analysis_only or r.split not in SPLITS:
            raise ValueError(f"{r.point_id}: analysis-only or split {r.split!r}")
        if r.point_id in seen:
            raise ValueError(f"duplicate point id {r.point_id}")
        seen.add(r.point_id)
        if SITE_TILE_DATASET_ID in terrain_dataset_ids(r.terrain_layers):
            raise ValueError(
                f"{r.point_id}: terrain stack uses a held-out site's 5 m map"
            )
    if rows:
        d, i = nearest_site([r.lat_deg for r in rows], [r.lon_deg for r in rows], sites)
        radius = np.array([r.exclusion_radius_m for r in rows])
        bad = np.flatnonzero(d < radius)
        if len(bad):
            r = rows[int(bad[0])]
            raise ValueError(
                f"{r.point_id} is {d[bad[0]]:.1f} m from {sites[int(i[bad[0]])].id}, "
                f"inside the {r.exclusion_radius_m:.0f} m exclusion radius"
                f" ({len(bad)} rows in all)"
            )
    dev = [r for r in rows if r.split == "dev"]
    train = [r for r in rows if r.split == "train"]
    if dev and train:
        d = min_distance_to_m(
            [r.lat_deg for r in dev],
            [r.lon_deg for r in dev],
            [r.lat_deg for r in train],
            [r.lon_deg for r in train],
        )
        buffer = np.array([r.dev_buffer_m for r in dev])
        bad = np.flatnonzero(d < buffer)
        if len(bad):
            r = dev[int(bad[0])]
            raise ValueError(
                f"dev point {r.point_id} is {d[bad[0]]:.1f} m from a training point, "
                f"inside its {r.dev_buffer_m:.0f} m dev buffer ({len(bad)} dev rows in all)"
            )
    return rows


def write_manifest(
    rows: Iterable[ManifestRow],
    path: str | Path,
    config: SamplingConfig | None = None,
    sites: Sequence[HeldOutSite] | None = None,
) -> Path:
    """Write the training/development manifest as CSV, after `check_rows`.

    Nothing is written if any row fails. With `config`, the configuration is
    also written next to the CSV as `<name>.config.json`, with the registry
    site ids the exclusion used and the dev blocks (`dev_block_layout`).
    Returns the CSV path.
    """
    sites = tuple(sites) if sites is not None else held_out_sites()
    rows = check_rows(rows, sites)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(MANIFEST_FIELDS)
        for r in rows:
            w.writerow(_format(getattr(r, name)) for name in MANIFEST_FIELDS)
    if config is not None:
        meta = {
            "sampler_version": SAMPLER_VERSION,
            "config": config.to_json_dict(),
            "excluded_site_ids": [s.id for s in sites],
            "dev_blocks": [asdict(b) for b in dev_block_layout(config, sites)],
            "schema": dict(MANIFEST_SCHEMA),
        }
        path.with_suffix(".config.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
    return path


def read_manifest(path: str | Path) -> tuple[ManifestRow, ...]:
    """Read a manifest written by `write_manifest` back into rows.

    Raises ValueError if the header isn't `MANIFEST_FIELDS` (so a version 1
    manifest, without the two dev columns, is refused).
    """
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = tuple(next(reader))
        if header != MANIFEST_FIELDS:
            raise ValueError(f"unexpected manifest header: {header}")
        out = []
        for cells in reader:
            v = dict(zip(header, cells, strict=True))
            out.append(
                ManifestRow(
                    point_id=v["point_id"],
                    lat_deg=float(v["lat_deg"]),
                    lon_deg=float(v["lon_deg"]),
                    band=v["band"],
                    split=v["split"],
                    H_m=float(v["H_m"]),
                    albedo_A0=float(v["albedo_A0"]),
                    window_starts_utc=tuple(v["window_starts_utc"].split(";")),
                    nearest_site_id=v["nearest_site_id"],
                    nearest_site_distance_m=float(v["nearest_site_distance_m"]),
                    exclusion_radius_m=float(v["exclusion_radius_m"]),
                    terrain_summary=v["terrain_summary"],
                    terrain_layers=v["terrain_layers"],
                    seed=int(v["seed"]),
                    sampler_version=v["sampler_version"],
                    analysis_only=v["analysis_only"] == "true",
                    dev_block=v["dev_block"],
                    dev_buffer_m=float(v["dev_buffer_m"]),
                )
            )
    return tuple(out)


# --- Exclusion area ---------------------------------------------------------------


def excluded_area(
    lat_min_deg: float,
    lat_max_deg: float,
    radius_m: float | Sequence[float],
    sites: Sequence[HeldOutSite] | None = None,
    n_rows: int = 20_000,
    sphere_radius_m: float = MOON_RADIUS_M,
) -> tuple[float, float]:
    """Area between two latitudes that lies within `radius_m` of any site:
    (excluded area in m^2, excluded fraction of the band's area).

    `radius_m` is one radius for every site, or one per site (for example
    exclusion circles and buffered dev blocks together).

    Deterministic quadrature, exact in longitude. The band is cut into
    `n_rows` rows of equal area (equal steps in sin(latitude)). At each row's
    middle latitude phi, the circle of radius r around a site at (phi_s,
    lambda_s) covers the longitudes within dlambda of lambda_s, where, from the
    spherical law of cosines,

        cos(r / R) = sin(phi) sin(phi_s) + cos(phi) cos(phi_s) cos(dlambda).

    The union of the sites' intervals (overlapping circles count once) gives
    the row's excluded fraction. Only the rows' latitude steps are
    approximated, so the error shrinks as 1 / n_rows.
    """
    sites = tuple(sites) if sites is not None else held_out_sites()
    s0, s1 = math.sin(math.radians(lat_min_deg)), math.sin(math.radians(lat_max_deg))
    band_area = 2.0 * math.pi * sphere_radius_m**2 * (s1 - s0)
    if not sites:
        return 0.0, 0.0
    r = np.broadcast_to(np.asarray(radius_m, float), (len(sites),))
    if not (r > 0.0).any():
        return 0.0, 0.0
    s = s0 + (np.arange(n_rows) + 0.5) * (s1 - s0) / n_rows
    phi = np.arcsin(s)[:, None]
    phs = np.radians([x.lat_deg for x in sites])[None, :]
    lam = np.array([x.lon_deg for x in sites])
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (np.cos(r / sphere_radius_m)[None, :] - np.sin(phi) * np.sin(phs)) / (
            np.cos(phi) * np.cos(phs)
        )
    # c >= 1: the circle misses this latitude; c <= -1: it covers the whole row.
    half = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    half[~np.isfinite(c) | (c >= 1.0)] = 0.0
    half[c <= -1.0] = 180.0
    half[:, r <= 0.0] = 0.0
    covered = np.zeros(n_rows)
    for k in np.flatnonzero(half.max(axis=1) > 0.0):
        covered[k] = _union_length(lam, half[k]) / 360.0
    frac = float(covered.mean())
    return frac * band_area, frac


def _union_length(centres_deg: NDArray, half_widths_deg: NDArray) -> float:
    """Total length, degrees, of the union of longitude intervals
    [c - h, c + h] on a circle of 360 degrees."""
    if half_widths_deg.max() >= 180.0:
        return 360.0
    intervals = []
    for c, h in zip(centres_deg, half_widths_deg, strict=True):
        if h <= 0.0:
            continue
        lo = (c - h) % 360.0
        hi = lo + 2.0 * h
        if hi > 360.0:  # wraps: split at 0
            intervals += [(lo, 360.0), (0.0, hi - 360.0)]
        else:
            intervals.append((lo, hi))
    intervals.sort()
    total, cur_lo, cur_hi = 0.0, None, None
    for lo, hi in intervals:
        if cur_hi is None or lo > cur_hi:
            if cur_hi is not None:
                total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
        else:
            cur_hi = max(cur_hi, hi)
    if cur_hi is not None:
        total += cur_hi - cur_lo
    return min(total, 360.0)


# --- Summary and command line ----------------------------------------------------


def summarize(result: SampleResult, sites: Sequence[HeldOutSite] | None = None) -> dict:
    """Per-band figures for a draw.

    Points and share, dev count and blocks, minimum distance to any site,
    minimum distance from a dev point to a training point, training candidates
    rejected by the sites and by the dev buffer, the band area the exclusion
    removes, and the further area the dev blocks and their buffers take from
    training (all blocks, of every band, counted where they reach this band).
    """
    sites = tuple(sites) if sites is not None else held_out_sites()
    out = {}
    n_total = len(result.rows)
    cfg = result.config
    blocks = result.dev_blocks
    train_all = [r for r in result.rows if r.split == "train"]
    pseudo = sites + tuple(
        HeldOutSite(b.block_id, b.lat_deg, b.lon_deg) for b in blocks
    )
    for band, st in zip(cfg.bands, result.band_stats, strict=True):
        rows = [r for r in result.rows if r.band == band.name]
        dev = [r for r in rows if r.split == "dev"]
        area_m2, frac = excluded_area(
            band.lat_min_deg, band.lat_max_deg, cfg.exclusion_radius_m, sites
        )
        radii = [cfg.exclusion_radius_m] * len(sites) + [
            b.radius_m + cfg.buffer_m for b in blocks
        ]
        _, frac_all = excluded_area(band.lat_min_deg, band.lat_max_deg, radii, pseudo)
        dev_train = min_distance_to_m(
            [r.lat_deg for r in dev],
            [r.lon_deg for r in dev],
            [r.lat_deg for r in train_all],
            [r.lon_deg for r in train_all],
        )
        own = [b for b in blocks if b.band == band.name]
        out[band.name] = {
            "points": st.n_points,
            "share": st.n_points / n_total if n_total else 0.0,
            "table_share": band.share,
            "dev": st.n_dev,
            "dev_blocks": len(own),
            "dev_blocks_with_points": len({r.dev_block for r in dev}),
            "dev_block_radius_km": own[0].radius_m / 1000.0 if own else None,
            "min_site_distance_km": (
                min(r.nearest_site_distance_m for r in rows) / 1000.0 if rows else None
            ),
            "min_dev_to_train_km": float(dev_train.min()) / 1000.0 if dev else None,
            "drawn": st.n_drawn,
            "rejected_sites": st.n_rejected_sites,
            "rejected_buffer": st.n_rejected_buffer,
            "rejected_fraction": st.n_rejected / st.n_drawn if st.n_drawn else 0.0,
            "excluded_area_km2": area_m2 / 1e6,
            "excluded_area_fraction": frac,
            "dev_and_buffer_area_fraction": frac_all - frac,
            "dev_and_buffer_share_of_usable": (
                (frac_all - frac) / (1.0 - frac) if frac < 1.0 else None
            ),
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """Command line: draw a manifest, write it, and print the per-band summary."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", type=Path, required=True, help="output folder (outside the repo)"
    )
    p.add_argument("--n-points", type=int, default=SamplingConfig.n_points)
    p.add_argument("--seed", type=int, default=SamplingConfig.seed)
    p.add_argument(
        "--radius-km", type=float, default=SamplingConfig.exclusion_radius_m / 1000.0
    )
    p.add_argument(
        "--dev-buffer-km",
        type=float,
        default=None,
        help="dev buffer D (default: the exclusion radius)",
    )
    p.add_argument("--bands", type=Path, help="band table JSON (default: BANDS_V2)")
    a = p.parse_args(argv)

    config = SamplingConfig(
        n_points=a.n_points,
        seed=a.seed,
        bands=bands_from_json(a.bands) if a.bands else BANDS_V2,
        exclusion_radius_m=a.radius_km * 1000.0,
        dev_buffer_m=None if a.dev_buffer_km is None else a.dev_buffer_km * 1000.0,
    )
    sites = held_out_sites()
    result = sample_training_points(config, sites)
    path = write_manifest(result.rows, a.out / "sampling_manifest.csv", config, sites)
    print(f"wrote {len(result.rows)} points to {path}")
    print(json.dumps(summarize(result, sites), indent=2))
    print(json.dumps(result.window_stats))


if __name__ == "__main__":
    main()
