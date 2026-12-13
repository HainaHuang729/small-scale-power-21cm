"""Physical mode matching, periodic group membership and volume controls at 25 Mpc/h."""
from itertools import product
import json

import numpy as np
import pytest
from scipy.fft import rfftn

from halo_box25_audit import CONTRASTS, SOURCES, large_shells, plan, report, validate
from halo_box25_table import rows, supplement
from halo_clustering import bands, cross_bias
from halo_offline import membership
from halo_plan import SEEDS, SHAPES
from halo_worker import noise, settings
from products import PAPER, QA


def test_new_boxes_match_particle_mass_and_exclude_the_unresolved_cut():
    p = plan()
    assert len(p["cases"]) == 16
    cases = {(c["side"], c["pm"], c["seed"], c["shape"]) for c in p["cases"]}
    assert cases == {
        (side, pm, seed, s)
        for side, pm in ((25, 512), (8, 128), (8, 256), (8, 512))
        for seed, s in product(SEEDS, SHAPES)
    }
    assert p["thresholds_msun"] == [3e8, 1e9]
    for case in p["cases"]:
        spec = settings(p, case)
        length = spec["length_hmpc"]
        assert length / spec["analysis_mesh"] == 0.25
        assert length / case["grid"] == 1 / 30
        assert spec["pm"] == case["pm"] and case["cutoff"] == 80 < np.pi * 30
        mass = 2.77537e11 * p["om"] / p["h"] / 30**3
        assert 1e8 / mass < p["min_group"] < p["min_particles"] < 3e8 / mass
    assert 8 / 256 < 25 / 512 < 8 / 128
    with pytest.raises(ValueError):
        validate(p, {}, {})


def test_coprime_modes_match_and_shells_reconstruct_the_filtered_draw():
    spec = dict(base=48, pilot_base=16, offset=20, large_base=80, large_offset=40, shared_cutoff=9)
    small, _ = noise(987, 32, 9, 8, nested=spec)
    big, _ = noise(987, 84, 9, 25, nested=spec)
    a, b = [rfftn(arr, norm="ortho") for arr in (small, big)]
    for xyz in product((-1, 0, 1), (-1, 0, 1), (0, 1)):
        j = np.array(xyz)
        if np.linalg.norm(j) * 2 * np.pi <= 9:
            assert a[tuple(8 * j)] == pytest.approx(b[tuple(25 * j)], abs=1e-13)
    assert abs(b[1, 0, 0]) > 1e-6
    assert abs(b[0, 0, 0]) < 1e-13 and abs(b[36, 0, 0]) < 1e-13
    w = large_shells(987, spec)
    k = np.sqrt(np.arange(len(w))) * (2 * np.pi / 25)
    assert w[(k > 0) & (k <= 9)].sum() == pytest.approx((big**2).sum(), rel=1e-12)
    with pytest.raises(ValueError):
        noise(987, 84, 9, 25, nested=dict(spec, large_base=70))


def test_twenty_five_bands_use_physical_edges_and_have_no_common_mode():
    n = 50
    indices = bands(25, n)
    assert {k: len(v) for k, v in indices.items()} == {"long": 122, "low": 898, "mid": 7196}
    wave = np.fft.fftfreq(n) * n * (2 * np.pi / 25)
    q = wave**2
    mod = np.sqrt(q[:, None, None] + q[None, :, None] + q[None, None, :]).ravel()
    for key, start, end in [("long", 0, np.pi / 4), ("low", np.pi / 4, np.pi / 2), ("mid", np.pi / 2, np.pi)]:
        assert np.array_equal(indices[key], np.flatnonzero((mod > 0) & (mod >= start) & (mod < end)))
    x = 2 * np.pi * np.arange(n)[:, None, None] / n
    a, b, c = [0.01 * np.cos(k * x) for k in (3, 4, 7)]
    one = np.ones((n,) * 3)
    result = cross_bias(one + a + b + c, one + 2 * a + 3 * b + 4 * c, 25)
    for key, value in zip(("long", "low", "mid"), (2, 3, 4), strict=True):
        assert result[key]["bias"] == pytest.approx(value)


def test_group_comparison_ignores_ranks_but_detects_particle_swaps():
    missing = 2147483647
    a = np.array([2, 1, 1, 2, missing])
    expected = membership(a, 2)
    assert expected == membership(np.array([1, 2, 2, 1, missing]), 2)
    assert expected != membership(np.array([1, 2, 1, 2, missing]), 2)
    assert expected != membership(np.array([2, 1, missing, 2, 1]), 2)
    for count in (1, 3):
        with pytest.raises(ValueError):
            membership(a, count)


def test_large_box_reports_and_results():
    data = report()
    saved = json.loads((QA / "halo_box25.json").read_text())
    assert data["sources_sha"] == saved["sources_sha"]
    assert rows(data) == (PAPER / "halo_box25.tex").read_text()
    assert supplement(data) == (QA / "halo_box25_summary.md").read_text()
    assert len(data["runs"]) == 16 and len(data["reference"]) == 4
    assert len(data["thresholds"]) == 4 and len(data["volume_mass_contributions"]) == 16
    for t, archived in zip(data["thresholds"], saved["thresholds"], strict=True):
        assert set(t["comparisons"]) == set(CONTRASTS)
        for name, test in t["comparisons"].items():
            assert len(test["trials"]) == 2
            if name.startswith("volume"):
                assert "common" not in test["checks"] and "long" not in test["checks"]
            for key, check in test["checks"].items():
                old = archived["comparisons"][name]["checks"][key]
                assert check["decision"] == old["decision"]
                for metric in ("max_change", "mesh_change"):
                    assert check[metric] == pytest.approx(old[metric], abs=1e-11)
        for row, old in zip(t["long_band"], archived["long_band"], strict=True):
            assert row["enhancement"] == pytest.approx(old["enhancement"])
            assert row["usable"] == old["usable"]
    for block in data["volume_mass_contributions"]:
        assert sum(block["relative"]) == pytest.approx(sum(block["second"]) / sum(block["first"]) - 1)
    receipts = json.loads(SOURCES.read_text())["runs"]
    assert sum("membership_z8" in r["inputs"] for r in receipts.values()) == 4


def test_long_band_from_direct_sums():
    """Check the new low-k signal without using the FFT band selector or halo count mesh."""
    from halo_box25_audit import CATALOGS

    c = plan()["cases"][0]
    label = c["label"]
    row = json.loads((QA / "halo_box25.json").read_text())["runs"][label]["z10"][1]
    with np.load(CATALOGS) as archive:
        matter = archive[label + "_z10_matter"].reshape((100,) * 3)
        centers = archive[label + "_z10_centers"][: row["halos"]].astype(float)
    f = np.arange(-3, 4)
    weights = np.exp(-2j * np.pi * np.outer(f, np.arange(100) + 0.5) / 100)
    m = np.einsum("ia,jb,kc,abc->ijk", weights, weights, weights, matter, optimize=True) / matter.sum()
    modes = np.array([v for v in product(f, repeat=3) if 0 < np.linalg.norm(v) < 25 / 8])
    hm = np.exp(-2j * np.pi * ((centers + 0.5) @ modes.T) / 100).mean(axis=0)
    mm = m[tuple((modes + 3).T)]
    result = row["fine"]["long"]
    assert result["modes"] == len(modes) == 122
    assert result["mm"] == pytest.approx(np.vdot(mm, mm).real, rel=1e-11)
    assert result["hm"] == pytest.approx(np.vdot(mm, hm).real, rel=1e-11)
