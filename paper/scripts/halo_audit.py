"""Compare paired FoF abundance, collapsed mass and clustering on a common band."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from halo_plan import CONFIRM, PLAN, SPECTRA, GRIDS, SEEDS, SHAPES, confirmation, design, tables
from halo_worker import cells
from products import INPUTS, OUTPUT, sha, write_json

SOURCES = INPUTS / "halo_sources.json"
PAIRS = INPUTS / "halo_catalogs.npz"


def snapshot(p, c, receipt, values):
    """All bins are cumulative and use total particle mass in a periodic box."""
    count = c["grid"] ** 3
    mass = receipt["particle_mass"]
    n = p["cells"]
    length = p["length_hmpc"] / p["h"]
    sizes, centers, particles, bound = [values[k] for k in ("sizes", "centers", "particles", "bound")]
    if (
        particles.shape != (n**3,)
        or particles.sum() != count
        or (particles < 0).any()
        or (sizes < p["min_group"]).any()
        or sizes.sum() > count
        or (np.diff(sizes) > 0).any()
        or centers.shape != (len(sizes), 3)
        or not np.isfinite(centers).all()
        or ((centers < 0) | (centers > length)).any()
        or bound.shape != (len(p["thresholds_msun"]), n**3)
        or (bound < 0).any()
        or (bound > particles).any()
        or (np.diff(bound, axis=0) > 0).any()
    ):
        raise ValueError("Invalid FoF catalog or cell counts")
    delta = particles / particles.mean() - 1
    density_bin = np.digitize(delta, [-0.25, 0.25])
    rows = []
    for j, threshold in enumerate(p["thresholds_msun"]):
        take = sizes * mass >= threshold
        if sizes[take].sum() != bound[j].sum():
            raise ValueError("FoF membership differs from bound mass")
        nc = int(take.sum())
        cc = np.bincount(cells(centers[take], length, n), minlength=n**3)
        slope = None
        if nc and delta @ delta > 0:
            slope = float(delta @ (cc / cc.mean() - 1) / (delta @ delta))
        by_density = []
        for k in range(3):
            mask = density_bin == k
            total = int(particles[mask].sum())
            by_density.append(
                dict(
                    n_cells=int(mask.sum()),
                    particles=total,
                    fraction=float(bound[j, mask].sum() / total) if total else None,
                )
            )
        rows.append(
            dict(
                mass=threshold,
                particles_at_cut=threshold / mass,
                halos=nc,
                per_mpc3=nc / length**3,
                fcoll=float(bound[j].sum() / count),
                cell_slope=slope,
                by_density=by_density,
            )
        )
    return rows


def initial_rms(p, c, growth):
    """Predict the ICU displacement and density rms from the common Fourier draw."""
    # Evaluate directly on 128^3, independently of the padded ICU white-noise grid.
    n = 128
    white = np.random.default_rng(c["seed"]).standard_normal((n,) * 3)
    w = np.abs(np.fft.rfftn(white, norm="ortho")) ** 2
    w[:, :, 1:-1] *= 2
    v = np.fft.fftfreq(n) * n
    q = np.sqrt(v[:, None, None] ** 2 + v[None, :, None] ** 2 + np.arange(n // 2 + 1)[None, None, :] ** 2)
    k = q * 2 * np.pi / p["length_hmpc"]
    keep = (k > 0) & (k <= c["cutoff"])
    k = k[keep]
    with np.load(SPECTRA) as spec:
        pk = np.exp(np.interp(np.log(k), np.log(spec["k_h_mpc"]), np.log(spec[c["shape"]])))
    variance = w[keep] * pk * growth**2 / p["length_hmpc"] ** 3
    return dict(
        displacement=float(np.sqrt((variance / (k * p["h"]) ** 2).sum())),
        density=float(np.sqrt(variance.sum())),
    )


def combined_plan():
    initial = json.loads(PLAN.read_text())
    extra = json.loads(CONFIRM.read_text())
    if initial != design() or extra != confirmation():
        raise ValueError("Unexpected halo experiment")
    return dict(initial, cases=initial["cases"] + extra["cases"])


def check_receipt(p, c, r, expected_plan, initial):
    src = r["inputs"]
    if r["smoke"] or r["case"] != c or expected_plan != src["plan"] or sha(SPECTRA) != src["spectrum"]:
        raise ValueError("Unverified run")
    n = c["grid"]
    length = p["length_hmpc"] / p["h"]
    expected = 2.77537e11 * p["h"] ** 2 * p["om"] * (length / n) ** 3
    np.testing.assert_allclose(
        [r["box"], r["particle_mass"], r["eps"]], [length, expected, length * 0.03 / n], rtol=5e-4
    )
    if r["sanity"]["particles"] != n**3 or r["sanity"]["bad_count"] != 0:
        raise ValueError("Invalid particle sanity report")
    stats = r["stats"]
    d1, d2 = stats["rms_disp_1_mpc"], stats["rms_disp_2_mpc"]
    if not 0 < d2 < d1 or not np.isfinite([d1, d2]).all():
        raise ValueError("Unexpected initial displacements")
    np.testing.assert_allclose(d1, initial["displacement"], rtol=1.0e-5, atol=0.0)


def validate(p, receipts, catalogs):
    if p != combined_plan() or set(receipts) != {c["label"] for c in p["cases"]}:
        raise ValueError("Wrong pilot inputs")
    with np.load(SPECTRA) as f:
        for name, expected in tables().items():
            np.testing.assert_allclose(f[name], expected, rtol=1e-9, atol=0.0)
    parent = {
        c["label"]: sha(path) for path in (PLAN, CONFIRM) for c in json.loads(path.read_text())["cases"]
    }
    shared = {}
    rows = {}

    def same(k, v):
        if shared.setdefault(k, v) != v:
            raise ValueError(f"Changed backend, phases or grid: {k}")

    for c in p["cases"]:
        label = c["label"]
        r = receipts[label]
        src = r["inputs"]
        for name in ("icu", "icu_sources", "gravity"):
            same(name, src[name])
        pair = (c["seed"], c["cutoff"])
        same(pair, src["modes"])
        same((*pair, c["grid"]), src["noise"])
        initial = initial_rms(p, c, r["growth"]["D1"])
        check_receipt(p, c, r, parent[label], initial)
        d1 = r["stats"]["rms_disp_1_mpc"]
        np.testing.assert_allclose(d1, shared.setdefault((*pair, c["shape"]), d1), rtol=1e-5)
        rows[label] = dict(initial=initial)
        for z in p["redshifts"]:
            key = f"z{z:g}"
            values = {
                k: catalogs[label + "_" + key + "_" + k] for k in ("sizes", "centers", "particles", "bound")
            }
            rows[label][key] = snapshot(p, c, r, values)
    if len({shared[(s, 80)] for s in SEEDS}) != len(SEEDS):
        raise ValueError("Duplicate independent phases")
    return rows


def read_catalogs(root, p):
    receipts = {}
    catalogs = {}
    for c in p["cases"]:
        label = c["label"]
        folder = root / label
        r = json.loads((folder / "receipt.json").read_text())
        path = folder / "catalog.npz"
        if r["catalog"] != sha(path):
            raise ValueError("Altered native catalog")
        receipts[label] = r
        with np.load(path) as f:
            catalogs.update({label + "_" + k: f[k] for k in f.files})
    return receipts, catalogs


def freeze(root):
    p = combined_plan()
    receipts, catalogs = read_catalogs(root, p)
    validate(p, receipts, catalogs)
    with tempfile.TemporaryDirectory(dir=INPUTS) as td:
        archive = Path(td) / PAIRS.name
        np.savez_compressed(archive, **catalogs)
        manifest = root.parent / "icu_build" / "sources.sha256"
        if any(r["inputs"]["icu_sources"] != sha(manifest) for r in receipts.values()):
            raise ValueError("Unverified ICU sources")
        result = dict(
            plan=sha(PLAN),
            confirmation=sha(CONFIRM),
            catalogs=sha(archive),
            runs=receipts,
            icu_manifest=manifest.read_text(),
        )
        write_json(Path(td) / SOURCES.name, result)
        archive.replace(PAIRS)
        (Path(td) / SOURCES.name).replace(SOURCES)


def ratio(num, den):
    return num / den if den else None


def comparison(a, b):
    """Compare two matched model pairs (coarse to fine, or cutoff 40 to 80)."""
    changes = {}
    for key in ("halos", "fcoll"):
        for name in SHAPES:
            changes[name + "_" + key] = ratio(b[name][key], a[name][key])
        x, y = [ratio(r["BT10"][key], r["PL"][key]) for r in (a, b)]
        changes["enhancement_" + key] = ratio(y, x) if y is not None else None
    resolved = all(
        row["particles_at_cut"] >= 64 and row["halos"] >= 20 for pair in (a, b) for row in pair.values()
    )
    ok = all(v is not None and abs(v - 1) <= 0.10 + 1e-12 for v in changes.values())
    return dict(ratios=changes, decision=("pass" if ok else "fail") if resolved else "sparse")


def report():
    p = combined_plan()
    raw = json.loads(SOURCES.read_text())

    digest = hashlib.sha256(raw["icu_manifest"].encode()).hexdigest()
    if any(r["inputs"]["icu_sources"] != digest for r in raw["runs"].values()):
        raise ValueError("Changed ICU build manifest")
    if raw["plan"] != sha(PLAN) or raw["confirmation"] != sha(CONFIRM) or raw["catalogs"] != sha(PAIRS):
        raise ValueError("Wrong halo inputs")
    with np.load(PAIRS) as f:
        rows = validate(p, raw["runs"], f)
    results = []
    for z in p["redshifts"]:
        for j, m in enumerate(p["thresholds_msun"]):

            def select(s, n, cut):
                return {
                    c["shape"]: rows[c["label"]][f"z{z:g}"][j]
                    for c in p["cases"]
                    if (c["seed"], c["grid"], c["cutoff"]) == (s, n, cut)
                }

            def resolution(cut):
                repeats = [
                    dict(seed=s, **comparison(select(s, GRIDS[0], cut), select(s, GRIDS[1], cut)))
                    for s in SEEDS
                ]
                flags = {r["decision"] for r in repeats}
                decision = "fail" if "fail" in flags else "sparse" if "sparse" in flags else "pass"
                return dict(decision=decision, resolution=repeats)

            band = [
                dict(
                    seed=s,
                    grid=n,
                    initial=(s, n) == (SEEDS[0], 192),
                    ratios=comparison(select(s, n, 40), select(s, n, 80))["ratios"],
                )
                for s in SEEDS
                for n in GRIDS
            ]
            results.append(
                dict(z=z, mass=m, **resolution(80), lower_cutoff=resolution(40), cutoff_changes=band)
            )
    return dict(sources_sha=sha(SOURCES), thresholds=results, runs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", type=Path)
    a = p.parse_args()
    if a.freeze:
        freeze(a.freeze)
    result = report()
    write_json(OUTPUT / "qa/halo_pilot.json", result)
    for r in result["thresholds"]:
        print(r["z"], r["mass"], r["decision"], [d["decision"] for d in r["resolution"]])
