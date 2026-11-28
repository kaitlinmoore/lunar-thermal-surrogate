"""Tests for lunar_thermal.sample_sites: the training-point sampler and leakage guard.

The exclusion and dev-buffer checks recompute distances with an independent
formula (the angle between unit vectors, from atan2 of their cross and dot
products) rather than the module's haversine, so a bug in one shows up as a
disagreement. Statistical tests use fixed seeds, so they are deterministic; each
states its threshold.

Window starts are moved to local midnight with the engine's SPICE kernels. Tests
that run without the kernels (CI) pass `mean_motion_midnight` instead, a
stand-in with the Sun's hour angle growing at the mean rate: it moves only the
window starts, never the points. The tests of the real alignment carry the
`data` marker.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from lss.registry.sites import load_sites
from lss.terrain.core import MOON_RADIUS_M
from lunar_thermal.sample_sites import (
    BANDS_V1,
    BANDS_V2,
    DEFAULT_SEPARATIONS_M,
    HOUR_ANGLE_RATE_DEG_S,
    KERNEL_COVERAGE_UTC,
    MANIFEST_FIELDS,
    MAX_MIDNIGHT_SHIFT_S,
    SAMPLER_VERSION,
    SIMILARITY_FIELDS,
    SITE_TILE_DATASET_ID,
    SYNODIC_MONTH_S,
    Band,
    HeldOutSite,
    ManifestRow,
    SamplingConfig,
    SimilarityPoint,
    _rng,
    band_counts,
    bands_from_json,
    cap_radius_m,
    check_rows,
    destination,
    destination_arrays,
    dev_block_layout,
    draw_area_uniform,
    draw_in_cap,
    excluded_area,
    great_circle_distance_m,
    held_out_sites,
    nearest_site,
    read_manifest,
    sample_similarity_pairs,
    sample_training_points,
    terrain_dataset_ids,
    validate_bands,
    write_manifest,
    write_similarity_points,
)

RADIUS = 50_000.0

#: Kolmogorov-Smirnov critical value at significance 0.001, asymptotic form:
#: reject uniformity if D > KS_C / sqrt(n). (c(alpha) = sqrt(-ln(alpha / 2) / 2).)
KS_C = math.sqrt(-math.log(0.001 / 2.0) / 2.0)  # 1.949

#: Tolerance on the Sun's hour angle at a window start, deg: 0.002 deg is 14 s
#: of the hour angle's motion. It covers rounding the start to a whole second
#: (0.00007 deg) and the parallax between the Moon's centre, which the sampler
#: uses, and the point, which the independent check uses (at most 0.0007 deg).
HOUR_ANGLE_TOL_DEG = 0.002


def independent_distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance from unit vectors: R * atan2(|a x b|, a . b)."""

    def unit(lat, lon):
        p, q = np.radians(lat), np.radians(lon)
        return np.stack(
            np.broadcast_arrays(
                np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)
            ),
            axis=-1,
        )

    a, b = unit(lat1, lon1), unit(lat2, lon2)
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    return MOON_RADIUS_M * np.arctan2(cross, np.sum(a * b, axis=-1))


def min_site_distance_m(lat, lon, sites):
    lat, lon = np.asarray(lat)[:, None], np.asarray(lon)[:, None]
    slat = np.array([s.lat_deg for s in sites])[None, :]
    slon = np.array([s.lon_deg for s in sites])[None, :]
    return independent_distance_m(lat, lon, slat, slon).min(axis=1)


def min_independent_distance_m(lat, lon, to_lat, to_lon, chunk=200):
    """Nearest-neighbour distance by the independent formula, in chunks."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    to_lat, to_lon = np.asarray(to_lat)[None, :], np.asarray(to_lon)[None, :]
    out = np.empty(len(lat))
    for i in range(0, len(lat), chunk):
        d = independent_distance_m(
            lat[i : i + chunk, None], lon[i : i + chunk, None], to_lat, to_lon
        )
        out[i : i + chunk] = d.min(axis=1)
    return out


def ks_uniform(u):
    """Kolmogorov-Smirnov statistic of a sample against U(0, 1)."""
    u = np.sort(np.asarray(u))
    n = len(u)
    i = np.arange(1, n + 1)
    return max(np.max(i / n - u), np.max(u - (i - 1) / n))


def mean_motion_midnight(lon, offsets, t0):
    """Stand-in for `align_to_local_midnight` without the kernels: the hour
    angle at longitude lon is lon + rate * t (mod 360) at t seconds after t0,
    and each start moves to the first instant at or after it where that is
    180 deg."""
    lon = np.asarray(lon, float)[:, None]
    ha = (lon + HOUR_ANGLE_RATE_DEG_S * offsets) % 360.0
    return offsets + np.ceil(((180.0 - ha) % 360.0) / HOUR_ANGLE_RATE_DEG_S).astype(
        np.int64
    )


def draw_with(config, sites):
    return sample_training_points(config, sites, align_windows=mean_motion_midnight)


@pytest.fixture(scope="module")
def sites():
    return held_out_sites()


@pytest.fixture(scope="module")
def draw(sites):
    """The v2 design at its planned size: 6,000 points, seed 0 (stand-in windows)."""
    return draw_with(SamplingConfig(n_points=6000, seed=0), sites)


@pytest.fixture(scope="module")
def large(sites):
    """20,000 points, seed 7 (stand-in windows)."""
    return draw_with(SamplingConfig(n_points=20_000, seed=7), sites)


@pytest.fixture(scope="module")
def pairs(sites):
    """The similarity study's sampler with 4 anchors per band."""
    return sample_similarity_pairs(n_anchors=4, sites=sites)


def _kernels_present():
    from lss.ephem.core import KernelsMissing, load_kernels

    try:
        load_kernels()
    except KernelsMissing:
        return False
    return True


# --- Site list ---------------------------------------------------------------


def test_sites_come_from_the_registry(sites):
    """All 23 held-out sites, exactly as the registry gives them."""
    reg = load_sites()
    assert len(sites) == 23
    assert len({s.id for s in sites}) == 23
    assert [(s.id, s.lat_deg, s.lon_deg) for s in sites] == [
        (s.id, s.location.lat, s.location.lon) for s in reg
    ]


def test_sites_are_never_emitted_as_samples(draw, pairs, sites):
    """No training, development or study point sits on, or near, a site."""
    site_ids = {s.id for s in sites}
    for pts in (draw.rows, pairs):
        lat = np.array([r.lat_deg for r in pts])
        lon = np.array([r.lon_deg for r in pts])
        assert min_site_distance_m(lat, lon, sites).min() >= RADIUS
        assert not site_ids & {r.point_id for r in pts}


# --- Distances on the sphere ------------------------------------------------------


def test_haversine_matches_the_independent_formula():
    rng = np.random.default_rng(1)
    lat1, lat2 = rng.uniform(-90, 90, (2, 5000))
    lon1, lon2 = rng.uniform(-180, 180, (2, 5000))
    d1 = great_circle_distance_m(lat1, lon1, lat2, lon2)
    d2 = independent_distance_m(lat1, lon1, lat2, lon2)
    np.testing.assert_allclose(d1, d2, rtol=0, atol=1e-3)
    # A quarter of a great circle, and the engine's radius.
    assert great_circle_distance_m(0, 0, 0, 90) == pytest.approx(
        math.pi / 2 * 1_737_400.0, abs=1e-6
    )


@pytest.mark.parametrize("bearing", [0.0, 45.0, 137.0, 270.0])
@pytest.mark.parametrize("dist", [1.0, 5e3, 50e3, 400e3])
def test_destination_lands_at_the_distance(bearing, dist):
    for lat, lon in [(0.67416, 23.47314), (-89.761966, -157.067197), (60.0, 179.9)]:
        lat2, lon2 = destination(lat, lon, bearing, dist)
        assert -180.0 <= lon2 < 180.0
        assert great_circle_distance_m(lat, lon, lat2, lon2) == pytest.approx(
            dist, abs=1e-4
        )
        a = destination_arrays(lat, lon, np.array([bearing]), np.array([dist]))
        assert (float(a[0][0]), float(a[1][0])) == (lat2, lon2)


def test_cap_radius_inverts_the_cap_area():
    for r in (1.0, 20e3, 500e3, 2_000e3):
        # 2 pi R^2 (1 - cos(r / R)), written as 4 pi R^2 sin^2(r / 2R) so the
        # 1 m cap's area is itself accurate.
        area = 4.0 * math.pi * MOON_RADIUS_M**2 * math.sin(r / (2 * MOON_RADIUS_M)) ** 2
        assert cap_radius_m(area) == pytest.approx(r, rel=1e-9)
        assert area == pytest.approx(cap_area(r), rel=1e-6 if r > 1e3 else 1e-2)


# --- Exclusion -----------------------------------------------------------------


def test_no_point_within_the_radius_large_draw(large, sites):
    """20,000 points (seed 7): every one at least 50 km from every site, by an
    independent distance formula; the recorded nearest site and distance agree."""
    lat = np.array([r.lat_deg for r in large.rows])
    lon = np.array([r.lon_deg for r in large.rows])
    d = min_site_distance_m(lat, lon, sites)
    assert d.min() >= RADIUS
    recorded = np.array([r.nearest_site_distance_m for r in large.rows])
    np.testing.assert_allclose(recorded, d, rtol=0, atol=1e-3)
    _, idx = nearest_site(lat, lon, sites)
    assert [sites[i].id for i in idx] == [r.nearest_site_id for r in large.rows]
    # The south polar bands are where the sites are: they must have rejected draws.
    stats = {s.band: s for s in large.band_stats}
    assert stats["south_near_pole"].n_rejected_sites > 0
    assert stats["south_polar"].n_rejected_sites > 0
    assert all(
        s.n_drawn == s.n_points - s.n_dev + s.n_rejected for s in large.band_stats
    )


def _row_at(lat, lon, **kw):
    base = {
        "point_id": "test-00000",
        "lat_deg": lat,
        "lon_deg": lon,
        "band": "mid",
        "split": "train",
        "H_m": 0.068,
        "albedo_A0": 0.12,
        "window_starts_utc": ("2030-01-01T00:00:00Z",),
        "nearest_site_id": "apollo-11",
        "nearest_site_distance_m": 1e9,  # deliberately wrong: the writer must recompute
        "exclusion_radius_m": RADIUS,
        "terrain_summary": "",
        "terrain_layers": "[]",
        "seed": 0,
        "sampler_version": SAMPLER_VERSION,
    }
    base.update(kw)
    return ManifestRow(**base)


@pytest.mark.parametrize("bearing", [0.0, 90.0, 200.0, 315.0])
def test_exclusion_boundary(sites, bearing, tmp_path):
    """A point 1 m inside a site's circle is excluded; one 1 m outside is not.

    Apollo 11 is used because no other site is within 300 km of it, so the
    point just outside its circle is outside every circle.
    """
    a11 = next(s for s in sites if s.id == "apollo-11")
    inside = destination(a11.lat_deg, a11.lon_deg, bearing, RADIUS - 1.0)
    outside = destination(a11.lat_deg, a11.lon_deg, bearing, RADIUS + 1.0)
    d_in, _ = nearest_site(*inside, sites)
    d_out, _ = nearest_site(*outside, sites)
    assert d_in[0] < RADIUS <= d_out[0]
    assert independent_distance_m(*inside, a11.lat_deg, a11.lon_deg) < RADIUS
    assert independent_distance_m(*outside, a11.lat_deg, a11.lon_deg) > RADIUS

    # The writer recomputes the distance and refuses the inside point...
    path = tmp_path / "m.csv"
    with pytest.raises(ValueError, match="exclusion radius"):
        write_manifest([_row_at(*inside)], path, sites=sites)
    assert not path.exists()
    # ...and accepts the outside one.
    write_manifest([_row_at(*outside)], path, sites=sites)
    assert len(read_manifest(path)) == 1


def test_sampler_rejects_inside_a_constructed_circle():
    """With one site at (0, 0) and a 500 km radius over a thin equatorial band,
    many candidates fall inside; none is kept. (No dev split: the band is only
    60 km wide, too narrow for dev blocks, which the layout refuses.)"""
    site = (HeldOutSite("test-site", 0.0, 0.0),)
    band = (Band("eq", -1.0, 1.0, 1.0),)
    cfg = SamplingConfig(
        n_points=2000, seed=3, bands=band, exclusion_radius_m=500e3, dev_fraction=0.0
    )
    res = draw_with(cfg, site)
    lat = np.array([r.lat_deg for r in res.rows])
    lon = np.array([r.lon_deg for r in res.rows])
    assert min_site_distance_m(lat, lon, site).min() >= 500e3
    # The circle spans about 33 of the band's 360 degrees of longitude.
    frac = res.band_stats[0].n_rejected / res.band_stats[0].n_drawn
    assert 0.06 < frac < 0.12
    with pytest.raises(ValueError, match="too narrow"):
        dev_block_layout(replace(cfg, dev_fraction=0.15), site)


# --- Bands -----------------------------------------------------------------------


def test_v2_band_table():
    validate_bands(BANDS_V2)
    assert [(b.name, b.lat_min_deg, b.lat_max_deg, b.share) for b in BANDS_V2] == [
        ("south_near_pole", -90.0, -86.0, 0.05),
        ("south_polar", -86.0, -80.0, 0.45),
        ("south_subpolar", -80.0, -74.0, 0.10),
        ("mid", -74.0, 74.0, 0.30),
        ("north_polar", 74.0, 90.0, 0.10),
    ]
    assert SamplingConfig().bands == BANDS_V2
    validate_bands(BANDS_V1)  # kept for reference


def test_near_pole_sub_band_in_the_draw(draw):
    """The sub-band comes from the table: 5% of points, all south of 86 S, and
    south_polar holds 45%, all at 80-86 S."""
    near = [r for r in draw.rows if r.band == "south_near_pole"]
    polar = [r for r in draw.rows if r.band == "south_polar"]
    assert len(near) == 300 and len(polar) == 2700
    assert all(-90.0 <= r.lat_deg <= -86.0 for r in near)
    assert all(-86.0 <= r.lat_deg <= -80.0 for r in polar)


def test_sub_band_bounds_change_without_code_changes(tmp_path, sites):
    """Moving the sub-band's edge to 87 S and its share to 0.08 is a table edit."""
    table = [
        {"name": "south_near_pole", "lat_min_deg": -90, "lat_max_deg": -87,
         "share": 0.08, "dev_blocks": 2},
        {"name": "south_polar", "lat_min_deg": -87, "lat_max_deg": -80, "share": 0.42},
        {"name": "rest", "lat_min_deg": -80, "lat_max_deg": 90, "share": 0.50},
    ]  # fmt: skip
    path = tmp_path / "bands.json"
    path.write_text(json.dumps(table))
    bands = bands_from_json(path)
    assert bands[0].dev_blocks == 2 and bands[1].dev_blocks == 4  # default
    res = draw_with(SamplingConfig(n_points=1000, bands=bands), sites)
    near = [r for r in res.rows if r.band == "south_near_pole"]
    assert len(near) == 80 and all(r.lat_deg <= -87.0 for r in near)


@pytest.mark.parametrize("n", [6000, 1001, 7])
def test_band_shares_match_the_table(n):
    """Counts are allocated, not drawn: within one point of share * n, summing to n."""
    counts = band_counts(n, BANDS_V2)
    assert sum(counts.values()) == n
    for b in BANDS_V2:
        assert abs(counts[b.name] - b.share * n) < 1.0


def test_band_shares_in_the_draw(draw):
    for b in BANDS_V2:
        assert sum(r.band == b.name for r in draw.rows) == round(b.share * 6000)
        rows = [r for r in draw.rows if r.band == b.name]
        assert all(b.lat_min_deg <= r.lat_deg <= b.lat_max_deg for r in rows)


def test_band_table_from_json_without_code_changes(tmp_path):
    table = [
        {"name": "south", "lat_min_deg": -90, "lat_max_deg": -60, "share": 0.7},
        {"name": "rest", "lat_min_deg": -60, "lat_max_deg": 90, "share": 0.3},
    ]
    path = tmp_path / "bands.json"
    path.write_text(json.dumps(table))
    bands = bands_from_json(path)
    res = draw_with(SamplingConfig(n_points=100, bands=bands), held_out_sites())
    assert sum(r.band == "south" for r in res.rows) == 70
    assert all(r.lat_deg <= -60 for r in res.rows if r.band == "south")


@pytest.mark.parametrize(
    "bands, message",
    [
        ((Band("a", -90, 0, 0.5), Band("b", -10, 90, 0.5)), "overlap"),
        ((Band("a", -90, 0, 0.5), Band("b", 0, 90, 0.4)), "sum"),
        ((Band("a", -90, 0, 0.5), Band("a", 0, 90, 0.5)), "duplicate"),
        ((Band("a", 10, 0, 1.0),), "latitudes"),
        ((Band("a", -90, 0, 1.0), Band("b", 0, 90, 0.0)), "positive"),
        ((Band("a", -90, 90, 1.0, dev_blocks=0),), "dev_blocks"),
    ],
)
def test_invalid_band_tables_are_refused(bands, message):
    with pytest.raises(ValueError, match=message):
        validate_bands(bands)


# --- Area-uniform sampling -------------------------------------------------------


@pytest.mark.parametrize("band", BANDS_V2, ids=lambda b: b.name)
def test_area_uniform_within_a_band(band):
    """sin(latitude), rescaled to [0, 1], is uniform within the band, and so is
    longitude: Kolmogorov-Smirnov at significance 0.001 on 20,000 draws."""
    n = 20_000
    lat, lon = draw_area_uniform(
        _rng(11, "test", band.name), n, band.lat_min_deg, band.lat_max_deg
    )
    s0, s1 = (
        math.sin(math.radians(band.lat_min_deg)),
        math.sin(math.radians(band.lat_max_deg)),
    )
    u = (np.sin(np.radians(lat)) - s0) / (s1 - s0)
    assert ks_uniform(u) < KS_C / math.sqrt(n)
    assert ks_uniform((lon + 180.0) / 360.0) < KS_C / math.sqrt(n)


def test_area_uniform_test_has_power():
    """The same test rejects latitude drawn uniformly in degrees (which crowds
    points towards the pole) in the 90-80 S cap."""
    n = 20_000
    lat = np.random.default_rng(11).uniform(-90.0, -80.0, n)
    s0, s1 = -1.0, math.sin(math.radians(-80.0))
    u = (np.sin(np.radians(lat)) - s0) / (s1 - s0)
    assert ks_uniform(u) > KS_C / math.sqrt(n)


@pytest.mark.parametrize("centre", [(10.0, 20.0), (-89.5, 0.0), (-80.0, 179.0)])
def test_draws_in_a_cap_are_area_uniform(centre):
    """Within a disc of radius r, (1 - cos(d / R)) / (1 - cos(r / R)) is uniform
    (d the distance from the centre) and so is the bearing, KS at 0.001 on
    20,000 draws; no draw lies outside the disc."""
    n, r = 20_000, 60e3
    lat, lon = draw_in_cap(_rng(3, "cap"), n, *centre, r)
    d = independent_distance_m(lat, lon, *centre)
    assert d.max() <= r + 1e-6
    u = (1.0 - np.cos(d / MOON_RADIUS_M)) / (1.0 - math.cos(r / MOON_RADIUS_M))
    assert ks_uniform(u) < KS_C / math.sqrt(n)
    # Bearing from the centre, from the east and north components.
    p0, l0 = np.radians(centre[0]), np.radians(centre[1])
    p, q = np.radians(lat), np.radians(lon)
    y = np.sin(q - l0) * np.cos(p)
    x = np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(q - l0)
    bearing = np.degrees(np.arctan2(y, x)) % 360.0
    assert ks_uniform(bearing / 360.0) < KS_C / math.sqrt(n)


def test_sampler_is_area_uniform_with_no_exclusion_and_no_dev(sites):
    """The full sampler with a zero radius and no dev split: sin(latitude)
    uniform in every band (KS at 0.001). With a positive radius, or dev
    blocks, training points are uniform over what the circles and buffers
    leave instead, so this check needs both off."""
    cfg = SamplingConfig(
        n_points=8000, seed=5, exclusion_radius_m=0.0, dev_fraction=0.0
    )
    res = draw_with(cfg, sites)
    assert {r.split for r in res.rows} == {"train"}
    for b in BANDS_V2:
        lat = np.array([r.lat_deg for r in res.rows if r.band == b.name])
        s0, s1 = (
            math.sin(math.radians(b.lat_min_deg)),
            math.sin(math.radians(b.lat_max_deg)),
        )
        u = (np.sin(np.radians(lat)) - s0) / (s1 - s0)
        assert ks_uniform(u) < KS_C / math.sqrt(len(u)), b.name


def test_batching_does_not_change_the_draw():
    """Drawing in two batches gives the same points as one batch."""
    a = draw_area_uniform(_rng(2, "x"), 1000, -90, -80)
    r = _rng(2, "x")
    b1, b2 = draw_area_uniform(r, 400, -90, -80), draw_area_uniform(r, 600, -90, -80)
    np.testing.assert_array_equal(a[0], np.concatenate([b1[0], b2[0]]))
    np.testing.assert_array_equal(a[1], np.concatenate([b1[1], b2[1]]))


# --- Spatially blocked dev split ---------------------------------------------------


def _dev_train_distance(result):
    dev = [r for r in result.rows if r.split == "dev"]
    train = [r for r in result.rows if r.split == "train"]
    return min_independent_distance_m(
        [r.lat_deg for r in dev],
        [r.lon_deg for r in dev],
        [r.lat_deg for r in train],
        [r.lon_deg for r in train],
    )


def test_every_dev_point_is_at_least_d_from_every_training_point(large):
    """(i) 20,000 points: no dev point within D = 50 km (the default, equal to
    the exclusion radius) of any training point, in any band, by the
    independent distance formula."""
    assert large.config.buffer_m == RADIUS
    assert all(r.dev_buffer_m == RADIUS for r in large.rows)
    assert _dev_train_distance(large).min() >= RADIUS
    # The buffer did work: training candidates were rejected by it.
    assert all(s.n_rejected_buffer > 0 for s in large.band_stats)


def test_dev_buffer_is_a_parameter(sites):
    """D can differ from the exclusion radius; it is enforced at its own value."""
    res = draw_with(SamplingConfig(n_points=4000, seed=2, dev_buffer_m=20e3), sites)
    assert all(r.dev_buffer_m == 20e3 for r in res.rows)
    assert _dev_train_distance(res).min() >= 20e3
    blocks = {b.block_id: b for b in res.dev_blocks}
    gaps = [
        great_circle_distance_m(a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg)
        - a.radius_m
        - b.radius_m
        for a in blocks.values()
        for b in blocks.values()
        if a.band == b.band and a.block_id < b.block_id
    ]
    assert min(gaps) >= 20e3


@pytest.mark.parametrize("fixture", ["draw", "large"])
def test_dev_share_per_band(fixture, request):
    """(ii) 15% of each band's points are dev (rounded half up: within one
    point), and the band counts are still exactly the table's."""
    res = request.getfixturevalue(fixture)
    n = len(res.rows)
    counts = band_counts(n, BANDS_V2)
    for b in BANDS_V2:
        rows = [r for r in res.rows if r.band == b.name]
        assert len(rows) == counts[b.name]
        n_dev = sum(r.split == "dev" for r in rows)
        assert n_dev == math.floor(0.15 * len(rows) + 0.5)
        assert abs(n_dev - 0.15 * len(rows)) <= 1.0


def test_dev_is_spread_over_separate_blocks(large):
    """(iii) Every band's dev points lie in more than one block; the blocks of
    a band are separate (a gap of at least D between discs), lie inside the
    band's latitudes, and every dev point lies inside its block's disc."""
    blocks = {b.block_id: b for b in large.dev_blocks}
    by_band = {}
    for b in blocks.values():
        by_band.setdefault(b.band, []).append(b)
    for band in BANDS_V2:
        own = by_band[band.name]
        assert len(own) == band.dev_blocks
        used = {
            r.dev_block for r in large.rows if r.band == band.name and r.split == "dev"
        }
        assert len(used) > 1 and used == {b.block_id for b in own}
        for a in own:
            rho_deg = math.degrees(a.radius_m / MOON_RADIUS_M)
            if band.lat_min_deg > -90:
                assert a.lat_deg - rho_deg >= band.lat_min_deg
            if band.lat_max_deg < 90:
                assert a.lat_deg + rho_deg <= band.lat_max_deg
            for b in own:
                if a.block_id < b.block_id:
                    gap = (
                        independent_distance_m(
                            a.lat_deg, a.lon_deg, b.lat_deg, b.lon_deg
                        )
                        - a.radius_m
                        - b.radius_m
                    )
                    assert gap >= RADIUS
    for r in large.rows:
        if r.split == "dev":
            b = blocks[r.dev_block]
            assert b.band == r.band
            d = independent_distance_m(r.lat_deg, r.lon_deg, b.lat_deg, b.lon_deg)
            assert d <= b.radius_m + 1e-3
        else:
            assert r.dev_block == ""


def test_dev_layout_is_reproducible_and_independent_of_counts(draw, large, sites):
    """(iv) The same seed gives the same blocks, whatever the number of points;
    another seed gives other blocks."""
    cfg = SamplingConfig(seed=0)
    assert dev_block_layout(cfg, sites) == draw.dev_blocks
    assert dev_block_layout(replace(cfg, n_points=123), sites) == draw.dev_blocks
    assert dev_block_layout(replace(cfg, seed=7), sites) == large.dev_blocks
    assert large.dev_blocks != draw.dev_blocks


def test_splits_by_point(draw):
    """(v) Each point has one split, carried by all of its windows; ids don't
    reveal the split (train and dev are interleaved)."""
    ids = [r.point_id for r in draw.rows]
    assert len(set(ids)) == len(ids)
    assert {r.split for r in draw.rows} == {"train", "dev"}
    split_of: dict[str, set[str]] = {}
    for r in draw.rows:
        for _ in r.window_starts_utc:
            split_of.setdefault(r.point_id, set()).add(r.split)
    assert all(len(s) == 1 for s in split_of.values())
    mid = [r.split for r in draw.rows if r.band == "mid"]
    assert "dev" in mid[: len(mid) // 2] and "dev" in mid[len(mid) // 2 :]


def test_writer_refuses_a_dev_point_near_a_training_point(sites, tmp_path):
    """The writer recomputes dev-to-training distances: a dev row 49 km from a
    training row with D = 50 km is refused; at 51 km it is written."""
    a = (40.0, 100.0)
    for dist, ok in ((49e3, False), (51e3, True)):
        b = destination(*a, 30.0, dist)
        rows = [
            _row_at(*a, point_id="mid-00000"),
            _row_at(*b, point_id="mid-00001", split="dev", dev_block="mid-b0",
                    dev_buffer_m=RADIUS),
        ]  # fmt: skip
        path = tmp_path / f"m{ok}.csv"
        if ok:
            write_manifest(rows, path, sites=sites)
            assert read_manifest(path) == tuple(rows)
        else:
            with pytest.raises(ValueError, match="dev buffer"):
                write_manifest(rows, path, sites=sites)
            assert not path.exists()


# --- Reproducibility --------------------------------------------------------------


def test_same_seed_same_manifest(draw, sites, tmp_path):
    again = draw_with(SamplingConfig(n_points=6000, seed=0), sites)
    assert again.rows == draw.rows
    p1 = write_manifest(draw.rows, tmp_path / "a.csv", sites=sites)
    p2 = write_manifest(again.rows, tmp_path / "b.csv", sites=sites)
    assert p1.read_bytes() == p2.read_bytes()
    other = draw_with(SamplingConfig(n_points=6000, seed=1), sites)
    assert other.rows != draw.rows
    assert all(r.seed == 0 and r.sampler_version == SAMPLER_VERSION for r in draw.rows)


def test_bands_draw_independently(draw, sites):
    """Changing one band's dev blocks, or the order of the table, leaves the
    other bands' points unchanged. (The north polar band's blocks and buffers
    are thousands of km from the southern bands.)"""
    bands = tuple(
        replace(b, dev_blocks=3) if b.name == "north_polar" else b for b in BANDS_V2
    )
    res = draw_with(SamplingConfig(n_points=6000, seed=0, bands=bands), sites)
    for name in ("south_near_pole", "south_polar", "south_subpolar"):
        assert [r for r in res.rows if r.band == name] == [
            r for r in draw.rows if r.band == name
        ]
    assert [r for r in res.rows if r.band == "north_polar"] != [
        r for r in draw.rows if r.band == "north_polar"
    ]
    rev = draw_with(SamplingConfig(n_points=6000, seed=0, bands=BANDS_V2[::-1]), sites)
    assert sorted(rev.rows, key=lambda r: r.point_id) == sorted(
        draw.rows, key=lambda r: r.point_id
    )


# --- Windows and parameters -------------------------------------------------------


def test_window_starts_stand_in(draw):
    """With the stand-in alignment: four starts per point, ascending, in
    different lunations, on or after 2025-01-01, each window inside kernel
    coverage, and each start at the stand-in's local midnight."""
    lo, hi = KERNEL_COVERAGE_UTC
    first = datetime(2025, 1, 1, tzinfo=UTC)
    last = datetime(2046, 1, 1, tzinfo=UTC) + timedelta(seconds=MAX_MIDNIGHT_SHIFT_S)
    length = timedelta(seconds=SYNODIC_MONTH_S)
    for r in draw.rows:
        starts = r.window_start_datetimes()
        assert len(starts) == 4
        assert list(starts) == sorted(starts)
        gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(starts)]
        assert min(gaps) > SYNODIC_MONTH_S / 2
        for t in starts:
            assert first <= t < last
            assert lo <= t and t + length <= hi
            s = (t - first).total_seconds()
            ha = (r.lon_deg + HOUR_ANGLE_RATE_DEG_S * s) % 360.0
            assert abs(ha - 180.0) < HOUR_ANGLE_RATE_DEG_S * 1.0 + 1e-9
    assert draw.window_stats["max_shift_s"] <= SYNODIC_MONTH_S
    assert draw.window_stats["rows_redrawn"] > 0  # same-lunation draws do happen


def test_windows_past_kernel_coverage_are_refused():
    cfg = SamplingConfig(window_start_end=datetime(2050, 11, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="kernel coverage"):
        cfg.validate()


@pytest.mark.data
def test_kernel_coverage_constant_is_inside_the_kernels():
    """The constant the sampler checks against lies inside the kernels' real
    coverage (needs the SPICE kernels under LSS_DATA_DIR)."""
    from lss.ephem.core import KernelsMissing, coverage_utc

    try:
        lo, hi = coverage_utc()
    except KernelsMissing:
        pytest.skip("SPICE kernels not present")
    assert lo <= KERNEL_COVERAGE_UTC[0] and KERNEL_COVERAGE_UTC[1] <= hi


def _independent_hour_angle_deg(lat, lon, t):
    """The Sun's hour angle at the point, from the engine's topocentric
    azimuth and elevation (seen from the point itself): with the Sun's
    direction s in east-north-up, HA = atan2(-s.east, s.r_eq), r_eq =
    cos(lat) up - sin(lat) north being the point's meridian direction in the
    equatorial plane."""
    from lss.ephem import topocentric, utc_to_et

    tp = topocentric("SUN", lat, lon, 0.0, utc_to_et(t))
    az, el = np.radians(tp.azimuth_deg[0]), np.radians(tp.elevation_deg[0])
    e, n, u = np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)
    p = math.radians(lat)
    return math.degrees(
        math.atan2(-e, math.cos(p) * u - math.sin(p) * n)
    ) % 360.0, float(tp.elevation_deg[0])


@pytest.mark.data
def test_window_starts_at_local_midnight(sites, draw):
    """With the engine's kernels: every start is at local midnight at its
    point (hour angle 180 deg within HOUR_ANGLE_TOL_DEG, checked independently
    from the engine's topocentric Sun), so the Sun is below the horizon at the
    wrap away from the poles; starts are on or after 2025-01-01 and every
    window ends inside the kernels' coverage. The points themselves are the
    stand-in draw's."""
    if not _kernels_present():
        pytest.skip("SPICE kernels not present")
    from lss.ephem import coverage_utc

    cfg = SamplingConfig(n_points=600, seed=0)
    real = sample_training_points(cfg, sites)
    stand_in = draw_with(cfg, sites)
    strip = [replace(r, window_starts_utc=()) for r in real.rows]
    assert strip == [replace(r, window_starts_utc=()) for r in stand_in.rows]
    assert real.window_stats["max_shift_s"] < MAX_MIDNIGHT_SHIFT_S
    lo, hi = coverage_utc()
    length = timedelta(seconds=SYNODIC_MONTH_S)
    for r in real.rows[::3]:
        for t in r.window_start_datetimes():
            ha, el = _independent_hour_angle_deg(r.lat_deg, r.lon_deg, t)
            assert abs(ha - 180.0) < HOUR_ANGLE_TOL_DEG, (r.point_id, t, ha)
            if abs(r.lat_deg) < 80.0:
                assert el < -8.0
            assert t >= datetime(2025, 1, 1, tzinfo=UTC)
            assert lo <= t and t + length <= hi


@pytest.mark.data
def test_next_local_midnight_is_the_first_one():
    """The midnight found is the first at or after the instant: the hour
    angle, sampled every hour from the instant, does not pass 180 deg before
    it; and the hour angle there is 180 deg."""
    if not _kernels_present():
        pytest.skip("SPICE kernels not present")
    from lss.ephem import utc_to_et
    from lunar_thermal.sample_sites import next_local_midnight_et, sun_hour_angle_deg

    rng = np.random.default_rng(4)
    t0 = datetime(2030, 3, 1, tzinfo=UTC)
    for lon, day in zip(
        rng.uniform(-180, 180, 12), rng.uniform(0, 400, 12), strict=True
    ):
        et0 = float(utc_to_et(t0 + timedelta(days=float(day)))[0])
        et = float(next_local_midnight_et(lon, et0))
        assert 0.0 <= et - et0 < 29.9 * 86400.0
        assert abs(float(sun_hour_angle_deg(lon, et)) - 180.0) < 1e-6
        hours = np.arange(et0, et - 1800.0, 3600.0)
        ha = sun_hour_angle_deg(lon, hours)
        crossed = (ha[:-1] < 180.0) & (ha[1:] >= 180.0)
        assert not crossed.any()


def test_parameters_inside_their_ranges(draw):
    h = np.array([r.H_m for r in draw.rows])
    a0 = np.array([r.albedo_A0 for r in draw.rows])
    assert h.min() >= 0.02 and h.max() <= 0.12
    assert a0.min() >= 0.05 and a0.max() <= 0.25
    # And they span the ranges (6,000 uniform draws).
    assert h.min() < 0.021 and h.max() > 0.119
    assert a0.min() < 0.052 and a0.max() > 0.248


# --- Terrain source ---------------------------------------------------------------


def test_every_point_records_its_terrain_stack(draw):
    for r in draw.rows:
        layers = json.loads(r.terrain_layers)
        assert layers and not r.terrain_summary.startswith("unsupported")
        assert layers[0]["role"] == "near_field" and layers[0]["min_range_m"] == 0.0
        assert layers[-1]["max_range_m"] == 400_000.0
        assert SITE_TILE_DATASET_ID not in terrain_dataset_ids(r.terrain_layers)

    def near(band):
        return {
            json.loads(r.terrain_layers)[0]["resolution_m"]
            for r in draw.rows
            if r.band == band
        }

    # The 10 m map holds the 5 km cap everywhere south of 84 S (TERRAIN_LAYERS),
    # so the whole sub-band has it; 86-80 S has both 10 m and 80 m near fields.
    assert near("south_near_pole") == {10.0}
    assert near("south_polar") == {10.0, 80.0}


def test_stacks_come_from_the_forcing_layers(draw):
    """Every row's stack is the resolver's over TERRAIN_LAYERS, the layers the
    forcing uses (no data: the resolver only reads the catalog). Where the 10 m
    map is the near field it holds every point within its 5 km of the row's
    point, and it is used to exactly 5 km."""
    from lss.registry.terrain import POLAR_10M, holds_cap, resolve
    from lunar_thermal.forcing import TERRAIN_LAYERS
    from lunar_thermal.sample_sites import _terrain_columns

    for r in draw.rows[::7]:
        stack = resolve(r.lat_deg, r.lon_deg, layers=TERRAIN_LAYERS)
        assert _terrain_columns(stack) == (r.terrain_summary, r.terrain_layers)
    for r in draw.rows:
        layers = json.loads(r.terrain_layers)
        on_10m = holds_cap(POLAR_10M, r.lat_deg, r.lon_deg, 5_000.0)
        assert (layers[0]["label"] == POLAR_10M.label) == on_10m
        if on_10m:
            assert layers[0]["resolution_m"] == 10.0
            assert layers[0]["max_range_m"] == 5_000.0
            assert layers[1]["label"] == "80 m polar map"


def test_writer_refuses_a_site_tile_stack(tmp_path, sites):
    layers = json.dumps([{"dataset_id": SITE_TILE_DATASET_ID}])
    with pytest.raises(ValueError, match="5 m map"):
        write_manifest(
            [_row_at(10.0, 10.0, terrain_layers=layers)],
            tmp_path / "m.csv",
            sites=sites,
        )


# --- Similarity-study points ------------------------------------------------------


def test_similarity_pairs(pairs, sites):
    """Per band, the anchors and one partner per separation, each at the
    requested distance from its anchor (within 1 mm, by the independent
    formula); every point at least 50 km from every site, by the independent
    formula; none on a 5 m site tile; reproducible."""
    assert all(isinstance(p, SimilarityPoint) for p in pairs)
    assert all(p.analysis_only and p.split == "analysis" for p in pairs)
    by_id = {p.point_id: p for p in pairs}
    assert len(by_id) == len(pairs)
    for band in BANDS_V2:
        anchors = [p for p in pairs if p.band == band.name and p.role == "anchor"]
        assert len(anchors) == 4
        assert all(band.lat_min_deg <= a.lat_deg <= band.lat_max_deg for a in anchors)
        for a in anchors:
            partners = [
                p for p in pairs if p.anchor_id == a.point_id and p.role == "partner"
            ]
            assert [p.separation_m for p in partners] == list(DEFAULT_SEPARATIONS_M)
            for p in partners:
                d = independent_distance_m(a.lat_deg, a.lon_deg, p.lat_deg, p.lon_deg)
                assert d == pytest.approx(p.separation_m, abs=1e-3)
    lat = np.array([p.lat_deg for p in pairs])
    lon = np.array([p.lon_deg for p in pairs])
    assert min_site_distance_m(lat, lon, sites).min() >= RADIUS
    assert all(
        SITE_TILE_DATASET_ID not in terrain_dataset_ids(p.terrain_layers) for p in pairs
    )
    assert sample_similarity_pairs(n_anchors=4, sites=sites) == pairs


def test_similarity_points_redraw_near_sites():
    """With one site and a 500 km minimum distance, partners on bearings
    towards the site are redrawn: none ends up within 500 km."""
    site = (HeldOutSite("s", 0.0, 0.0),)
    band = (Band("eq", -10.0, 10.0, 1.0),)
    pts = sample_similarity_pairs(
        band, n_anchors=10, seed=1, min_site_distance_m=500e3, sites=site
    )
    lat = np.array([p.lat_deg for p in pts])
    lon = np.array([p.lon_deg for p in pts])
    assert min_site_distance_m(lat, lon, site).min() >= 500e3
    assert len(pts) == 10 * (1 + len(DEFAULT_SEPARATIONS_M))


def test_similarity_points_cannot_reach_a_training_manifest(
    draw, pairs, sites, tmp_path
):
    path = tmp_path / "m.csv"
    with pytest.raises(TypeError):
        write_manifest(pairs, path, sites=sites)
    with pytest.raises(TypeError):  # one mixed into real rows
        write_manifest([*draw.rows[:10], pairs[0]], path, sites=sites)
    assert not path.exists()
    # A training row relabelled as analysis-only, or given another split, is refused too.
    for bad in (
        replace(draw.rows[0], analysis_only=True),
        replace(draw.rows[0], split="analysis"),
    ):
        with pytest.raises(ValueError):
            check_rows([bad], sites)
    # And the study's writer refuses training rows.
    with pytest.raises(TypeError):
        write_similarity_points([draw.rows[0]], tmp_path / "a.csv")
    out = write_similarity_points(pairs, tmp_path / "a.csv")
    assert out.read_text().splitlines()[0].split(",") == list(SIMILARITY_FIELDS)
    assert not ({r.point_id for r in draw.rows} & {p.point_id for p in pairs})


# --- Manifest round trip ----------------------------------------------------------


def test_manifest_round_trip(draw, sites, tmp_path):
    cfg = SamplingConfig(n_points=6000, seed=0)
    path = write_manifest(draw.rows, tmp_path / "manifest.csv", cfg, sites)
    header = path.read_text().splitlines()[0].split(",")
    assert header == list(MANIFEST_FIELDS)
    assert header[-2:] == ["dev_block", "dev_buffer_m"]  # v2 appends two columns
    assert read_manifest(path) == draw.rows
    meta = json.loads(path.with_suffix(".config.json").read_text())
    assert meta["sampler_version"] == "2"
    assert meta["config"]["seed"] == 0
    assert meta["config"]["exclusion_radius_m"] == RADIUS
    assert meta["config"]["dev_buffer_m"] == RADIUS
    assert meta["excluded_site_ids"] == [s.id for s in sites]
    assert [b["block_id"] for b in meta["dev_blocks"]] == [
        b.block_id for b in draw.dev_blocks
    ]
    assert list(meta["schema"]) == list(MANIFEST_FIELDS)


def test_a_v1_manifest_header_is_refused(tmp_path):
    path = tmp_path / "v1.csv"
    path.write_text(",".join(MANIFEST_FIELDS[:-2]) + "\n")
    with pytest.raises(ValueError, match="header"):
        read_manifest(path)


def test_duplicate_ids_refused(draw, sites):
    with pytest.raises(ValueError, match="duplicate"):
        check_rows([draw.rows[0], draw.rows[0]], sites)


# --- Excluded area ----------------------------------------------------------------


def cap_area(r):
    return 2.0 * math.pi * MOON_RADIUS_M**2 * (1.0 - math.cos(r / MOON_RADIUS_M))


@pytest.mark.parametrize("lat", [0.0, -60.0, -89.9])
def test_excluded_area_of_one_circle(lat):
    """One circle wholly inside the band: its area is the spherical cap's,
    2 pi R^2 (1 - cos(r / R)), including a circle that covers the pole."""
    site = (HeldOutSite("s", lat, 30.0),)
    area, _ = excluded_area(max(-90.0, lat - 5.0), lat + 5.0, RADIUS, site)
    assert area == pytest.approx(cap_area(RADIUS), rel=1e-4)


def test_excluded_area_counts_overlap_once():
    one = (HeldOutSite("a", -45.0, 10.0),)
    twice = (*one, HeldOutSite("b", -45.0, 10.0))
    assert excluded_area(-90, 0, RADIUS, twice)[0] == pytest.approx(
        excluded_area(-90, 0, RADIUS, one)[0], rel=1e-9
    )
    # A circle straddling the band edge is split between the bands.
    edge = (HeldOutSite("e", -80.0, 0.0),)
    total = sum(excluded_area(a, b, RADIUS, edge)[0] for a, b in [(-90, -80), (-80, 0)])
    assert total == pytest.approx(cap_area(RADIUS), rel=1e-3)


def test_excluded_area_with_one_radius_per_circle():
    """Two disjoint circles of different radii: the sum of their caps."""
    two = (HeldOutSite("a", 10.0, 0.0), HeldOutSite("b", 10.0, 90.0))
    area, _ = excluded_area(0.0, 20.0, [30e3, 70e3], two)
    assert area == pytest.approx(cap_area(30e3) + cap_area(70e3), rel=1e-4)


def test_rejection_rate_matches_excluded_area(draw, sites):
    """The south polar bands' site-rejected fraction of training candidates
    estimates their excluded area: they agree within 4 binomial standard
    errors. (Site rejection is tested first, on area-uniform candidates.)"""
    for name, lo, hi in (
        ("south_near_pole", -90.0, -86.0),
        ("south_polar", -86.0, -80.0),
    ):
        st = next(s for s in draw.band_stats if s.band == name)
        _, frac = excluded_area(lo, hi, RADIUS, sites)
        se = math.sqrt(frac * (1 - frac) / st.n_drawn)
        assert abs(st.n_rejected_sites / st.n_drawn - frac) < 4 * se


@pytest.mark.data
def test_a_south_polar_row_records_the_stack_its_forcing_uses(draw):
    """For a south-polar training point on the 10 m map, the stack the sampler
    records is the stack compute_forcing uses there (same layers, roles and ray
    ranges), with the 10 m near field to 5 km (needs the kernels and the polar
    maps, including the 10 m map; computes or loads one 0.1 m horizon)."""
    import warnings

    from lss.datafiles import get
    from lunar_thermal.forcing import compute_forcing

    ids = ("naif0012", "pck00010", "de421_spk", "moon_pa_de421", "moon_fk")
    ids += ("moon_assoc_me", "ldem_80s_80m", "ldem_60s_240m", "ldem_83s_10m")
    if not all(get(i).path.is_file() for i in ids):
        pytest.skip("needs kernels and the polar maps in LSS_DATA_DIR")
    row = next(
        r
        for r in draw.rows
        if r.band == "south_polar"
        and json.loads(r.terrain_layers)[0]["label"] == "10 m polar map"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = compute_forcing(
            row.lat_deg,
            row.lon_deg,
            0.1,
            datetime(2027, 1, 1, tzinfo=UTC),
            a0=row.albedo_A0,
        )
    keys = ("label", "role", "resolution_m", "min_range_m", "max_range_m")
    recorded = [{k: layer[k] for k in keys} for layer in json.loads(row.terrain_layers)]
    used = [{k: layer[k] for k in keys} for layer in f.terrain_layers]
    assert recorded == used
    assert used[0]["resolution_m"] == 10.0 and used[0]["max_range_m"] == 5_000.0
    assert f.horizon_missing_samples == 0
