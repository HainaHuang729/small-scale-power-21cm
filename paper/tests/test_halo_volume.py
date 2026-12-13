"""Band-limited initial conditions, matched volumes, finite-scale bias and data guards."""
import json
import struct

import numpy as np
import pytest
from scipy.fft import rfftn

from halo_audit import combined_plan
from halo_clustering import bands, block_sum, cross_bias, measure
from halo_plan import SEEDS, SHAPES
from halo_volume_audit import shells, validate
from halo_volume_plan import VOLUME, experiment
from halo_volume_stats import assess, changes, contrasts, mass_contributions, trial
from halo_worker import noise, reduce_snapshot, settings


def test_pairs_match_in_mass_and_physical_force_scale():
    p = experiment()
    assert json.loads(VOLUME.read_text()) == p
    assert len(p["cases"]) == 28 and len({c["label"] for c in p["cases"]}) == 28
    cases = combined_plan()["cases"] + p["cases"]
    expected = {
        (*arm, seed, model) for _, x, y in contrasts() for arm in (x, y) for seed in SEEDS for model in SHAPES
    }
    assert len(expected) == 44
    assert expected == {(c.get("side", 4), c["grid"], c["cutoff"], c["seed"], c["shape"]) for c in cases}
    for c in p["cases"]:
        d = settings(p, c)
        assert d["length_hmpc"] / d["pm"] == 4 / 256
        assert d["length_hmpc"] / d["analysis_mesh"] == 1 / 8
        assert c["cutoff"] < np.pi * c["grid"] / c["side"]
    for name, a, b in contrasts():
        if name.startswith("volume"):
            assert a[0] / a[1] == b[0] / b[1] and a[2] == b[2]
    with pytest.raises(ValueError):
        validate(p, {}, {}, {})


def test_shared_modes_and_independent_power_calculation():
    spec = dict(base=48, pilot_base=16, shared_cutoff=8, offset=20)
    seed = 911
    large, _ = noise(seed, 56, 15, 8, nested=spec)
    small, _ = noise(seed, 32, 15, 4, nested=spec)
    old, _ = noise(seed, 32, 8, 4, base=16)
    matched, _ = noise(seed, 32, 8, 4, nested=spec)
    np.testing.assert_array_equal(matched, old)
    a, b = rfftn(large, norm="ortho"), rfftn(small, norm="ortho")
    m = np.arange(-9, 10)
    z = np.arange(10)
    np.testing.assert_allclose(a[np.ix_(2 * m, 2 * m, 2 * z)], b[np.ix_(m, m, z)], atol=2e-14)
    assert abs(a[1, 0, 0]) > 1e-6
    assert abs(b[8, 0, 0]) > 1e-6
    assert abs(a[20, 0, 0]) < 1e-13
    sums = shells(seed, spec)
    for side, field in ((4, small), (8, large)):
        w = sums[side]
        k = np.sqrt(np.arange(len(w))) * (2 * np.pi / 8)
        assert w[(k > 0) & (k <= 15)].sum() == pytest.approx((field**2).sum())
    with pytest.raises(ValueError):
        noise(seed, 56, 15, 8, nested=dict(spec, pilot_base=10))


def test_linear_cross_bias_and_bands():
    n = 32
    x = np.arange(n)[:, None, None] * (2 * np.pi / n)
    y = np.arange(n)[None, :, None] * (2 * np.pi / n)
    one = np.ones((n, n, n))
    a, b = 0.04 * np.cos(x), 0.07 * np.sin(2 * y)
    h = 2 * a + 3 * b + 0.01 * np.cos(5 * x)
    r = cross_bias(200 * (one + a + b), 20 * (one + h), 8)
    assert [r[k]["modes"] for k in ("low", "mid", "common")] == [26, 224, 26]
    assert r["low"]["bias"] == pytest.approx(2)
    assert r["mid"]["bias"] == pytest.approx(3)
    assert r["common"]["bias"] == pytest.approx(3)
    assert len(bands(4, 16)["mid"]) == 26
    assert "low" not in bands(4, 16)
    assert cross_bias(one, one, 4)["mid"]["bias"] is None
    assert cross_bias(one + a, 0 * one, 4)["mid"]["bias"] is None
    with pytest.raises(ValueError):
        cross_bias(one, one[:2], 8)


def test_compact_count_mesh_and_periodic_group(tmp_path):
    raw = tmp_path / "xyz.bin"
    fof = tmp_path / "xyz.bin.fof.bin"
    coords = np.array(
        [
            [0.99, 0.11, 0.09],
            [0.02, 0.11, 0.09],
            [0.51, 0.50, 0.59],
            [0.53, 0.53, 0.61],
            [0.68, 0.72, 0.21],
            [0.87, 0.41, 0.22],
            [0.33, 0.22, 0.88],
            [0.25, 0.9, 0.7],
        ],
        dtype="<f8",
    )
    raw.write_bytes(struct.pack("<Q2d", 8, 1.0, 0.1) + coords.tobytes())
    ids = np.array([1, 1, 2, 2] + [2147483647] * 4, dtype="<i8")
    fof.write_bytes(struct.pack("<4Q3d", 8, 2, 2, 2, 1.0, 0.1, 0.1) + ids.tobytes())
    spec = dict(
        cells=4, length_hmpc=4, h=4, min_group=2, link_ratio=0.2, thresholds_msun=[2, 3], analysis_mesh=16
    )
    c = dict(grid=2)
    values = reduce_snapshot(raw, 9, spec, c, 1.0)
    assert values["centers"][0, 0] == 0
    np.testing.assert_array_equal(
        block_sum(values["matter"].reshape((16,) * 3), 4).ravel(), values["particles"]
    )
    r = measure(spec, c, dict(particle_mass=1.0), values)
    assert r[0]["halos"] == 2 and r[0]["fcoll"] == 0.5
    assert r[1]["fine"]["mid"]["bias"] is None
    values["matter"][0] += 1
    with pytest.raises(ValueError):
        measure(spec, c, dict(particle_mass=1.0), values)


def test_separate_resolution_and_assignment_gates():
    p = experiment()

    def arm(n, f, slope, coarse=1.0):
        return dict(
            halos=n,
            particles_at_cut=80,
            per_mpc3=f,
            fcoll=0.04,
            cell_slope=slope,
            fine={"mid": {"bias": 1.0}},
            coarse={"mid": {"bias": coarse}},
        )

    a = {k: arm(25, 1.0, 1.0) for k in SHAPES}
    b = {k: arm(200, 1.0, 1.0) for k in SHAPES}

    def verdict():
        return assess(p, [dict(seed=s, **trial(p, a, b)) for s in SEEDS])

    assert all(q["decision"] == "pass" for q in verdict().values())
    b["PL"] = arm(200, 1.0, 0.8, 1.25)
    assert verdict()["abundance"]["decision"] == "pass"
    assert verdict()["cell_slope"]["decision"] == "fail"
    assert verdict()["mid"]["decision"] == "mesh"
    b["PL"] = arm(200, 0.91, -1.0)
    b["BT10"] = arm(200, 1.09, 1.0)
    assert verdict()["abundance"]["decision"] == "fail"
    assert verdict()["cell_slope"]["decision"] == "unresolved"
    b["PL"] = arm(19, 1.0, 1.0)
    assert verdict()["abundance"]["decision"] == "sparse"
    assert changes([0.0, 1.0], [1.0, 1.0]) is None
    with pytest.raises(ValueError):
        assess(p, [dict(seed=SEEDS[0], **trial(p, a, b))])


def test_mass_changes_are_additive_across_bins():
    def cumulative(values):
        return [dict(mass=t, fcoll=x) for t, x in zip((1e8, 3e8, 1e9), values, strict=True)]

    a = cumulative([0.10, 0.07, 0.02])
    b = cumulative([0.12, 0.08, 0.04])
    v = mass_contributions(a, b)
    assert v["relative"] == pytest.approx([0.1, -0.1, 0.2])
    assert sum(v["delta"]) == pytest.approx(0.02)
    assert mass_contributions(cumulative([0, 0, 0]), b)["relative"] is None
    with pytest.raises(ValueError):
        mass_contributions(a, b[:-1])
    with pytest.raises(ValueError):
        mass_contributions(a, cumulative([0.2, 0.05, 0.1]))
