"""Audit initial modes and replay the matched-volume experiment from particle counts."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import halo_audit as pilot
from halo_clustering import measure
from halo_plan import SEEDS, SPECTRA
from halo_volume_plan import PILOT_SOURCES, VOLUME, experiment
from halo_volume_stats import compare, trial
from halo_worker import settings
from products import INPUTS, OUTPUT, sha, write_json

CATALOGS = INPUTS / "halo_volume_catalogs.npz"
SOURCES = INPUTS / "halo_volume_sources.json"
FIELDS = ("sizes", "centers", "particles", "bound", "matter")


def shells(seed, spec):
    """Independently bin the power of the unpadded Gaussian draws by squared mode index."""
    n = spec["base"]
    old = spec["pilot_base"]

    # Use NumPy here. The worker uses SciPy and explicitly pads to the particle grid.
    def power(size, key):
        white = np.random.default_rng(key).standard_normal((size,) * 3)
        modes = np.fft.rfftn(white, norm="ortho")
        weights = np.abs(modes) ** 2
        weights[:, :, 1:-1] *= 2
        return weights

    w = power(n, seed + spec["offset"])
    original = power(old, seed)
    y = np.rint(np.fft.fftfreq(n) * n).astype(int)
    z = np.arange(n // 2 + 1)
    yz = y[:, None] ** 2 + z[None, :] ** 2
    shared = (y[:, None] % 2 == 0) & (z[None, :] % 2 == 0)
    radius2 = (spec["shared_cutoff"] * 8 / (2 * np.pi)) ** 2
    counts = {side: np.zeros(3 * (n // 2) ** 2 + 1) for side in (4, 8)}
    for x in y:
        q2 = x * x + yz
        if x % 2 == 0:
            j, k = np.nonzero(shared & (q2 <= radius2))
            w[x, j, k] = original[x // 2, y[j] // 2, k // 2]
            # Keep both histograms in units of the larger box's fundamental mode.
            selected = q2[shared]
            hist = np.bincount(selected, weights=w[x][shared])
            counts[4][: len(hist)] += hist
        hist = np.bincount(q2.ravel(), weights=w[x].ravel())
        counts[8][: len(hist)] += hist
    return counts


def initial_from_shells(weights, side, shape, cutoff, growth, h, lattice_side=8):
    k = np.sqrt(np.arange(len(weights))) * (2 * np.pi / lattice_side)
    keep = (k > 0) & (k <= cutoff)
    k = k[keep]
    with np.load(SPECTRA) as f:
        pk = np.exp(np.interp(np.log(k), np.log(f["k_h_mpc"]), np.log(f[shape])))
    variance = weights[keep] * pk * growth**2 / side**3
    return dict(
        displacement=float(np.sqrt((variance / (k * h) ** 2).sum())),
        density=float(np.sqrt(variance.sum())),
    )


def batches(p):
    """One additional matched model pair checks the change in GPU partition."""
    cases = p["cases"]
    yield "volume", "", [c for c in cases if c["grid"] != 432]
    yield "volume48", "", [c for c in cases if c["grid"] == 432]
    yield (
        "hardware",
        "repeat_",
        [c for c in cases if c["grid"] == 384 and c["cutoff"] == 120 and c["seed"] == SEEDS[0]],
    )


def validate(p, receipts, catalogs, archived):
    expected = {prefix + c["label"]: c for _, prefix, cases in batches(p) for c in cases}
    if p != experiment() or set(receipts) != set(expected):
        raise ValueError("Incomplete or mismatched volume runs")
    expected_keys = {
        f"{label}_z{z:g}_{field}" for label in receipts for z in p["redshifts"] for field in FIELDS
    }
    if set(catalogs) != expected_keys:
        raise ValueError("Incomplete halo snapshots")
    baseline = json.loads(PILOT_SOURCES.read_text())["runs"]
    anchor = next(iter(baseline.values()))
    phase_hashes = {}
    rows = {}

    def require_match(key, value):
        if not value or value != phase_hashes.setdefault(key, value):
            raise ValueError(f"Inconsistent random modes at {key}")

    for seed in SEEDS:
        hist = shells(seed, p["nested"])
        for label, r in baseline.items():
            c = r["case"]
            if c["seed"] != seed:
                continue
            old = initial_from_shells(hist[4], 4, c["shape"], c["cutoff"], r["growth"]["D1"], p["h"])
            np.testing.assert_allclose(
                [old[k] for k in ("displacement", "density")],
                [archived[label]["initial"][k] for k in ("displacement", "density")],
                rtol=1e-9,
                atol=0.0,
            )
        for label, c in expected.items():
            if c["seed"] != seed:
                continue
            r = receipts[label]
            if label != c["label"]:
                original = receipts[c["label"]]
                if r["inputs"] != original["inputs"] or (r["job"] and r["job"] == original["job"]):
                    raise ValueError("The hardware repeat needs identical inputs and a separate run")
            spec = settings(p, c)
            side = c["side"]
            src = r["inputs"]
            for key in ("icu", "icu_sources", "gravity"):
                if src[key] != anchor["inputs"][key]:
                    raise ValueError("Changed simulator")
            if r["growth"] != anchor["growth"]:
                raise ValueError("Different growth factor")
            family = (seed, side, c["cutoff"])
            require_match(family, src["modes"])
            require_match((*family, c["grid"]), src["noise"])
            initial = initial_from_shells(
                hist[side], side, c["shape"], c["cutoff"], r["growth"]["D1"], p["h"]
            )
            pilot.check_receipt(spec, c, r, sha(VOLUME), initial)
            rows[label] = dict(initial=initial)
            for z in p["redshifts"]:
                key = f"z{z:g}"
                data = {k: catalogs[f"{label}_{key}_{k}"] for k in FIELDS}
                rows[label][key] = measure(spec, c, r, data)
    if len(set(phase_hashes.values())) != len(phase_hashes):
        raise ValueError("Different seeds, grids or cutoffs reused a draw")
    return rows


def freeze(root):
    p = experiment()
    if p != json.loads(VOLUME.read_text()):
        raise ValueError("Different frozen design")
    receipts, data = {}, {}
    for folder, prefix, cases in batches(p):
        group, counts = pilot.read_catalogs(root / folder, dict(cases=cases))
        receipts.update({prefix + k: v for k, v in group.items()})
        data.update({prefix + k: v for k, v in counts.items()})
    validate(p, receipts, data, pilot.report()["runs"])
    with tempfile.TemporaryDirectory(dir=INPUTS) as tmp:
        archive = Path(tmp) / CATALOGS.name
        np.savez_compressed(archive, **data)
        manifest = Path(tmp) / SOURCES.name
        write_json(manifest, dict(plan=sha(VOLUME), catalogs=sha(archive), runs=receipts))
        archive.replace(CATALOGS)
        manifest.replace(SOURCES)


def report():
    p = json.loads(VOLUME.read_text())
    raw = json.loads(SOURCES.read_text())
    if raw["plan"] != sha(VOLUME) or raw["catalogs"] != sha(CATALOGS):
        raise ValueError("Volume inputs changed")
    archived = pilot.report()["runs"]
    with np.load(CATALOGS) as archive:
        runs = validate(p, raw["runs"], archive, archived)
    records = [(c, archived[c["label"]]) for c in pilot.combined_plan()["cases"]]
    records += [(c, runs[c["label"]]) for c in p["cases"]]
    repeated = {c["shape"]: c["label"] for _, prefix, cases in batches(p) if prefix for c in cases}
    controls = []
    for z in p["redshifts"]:
        for i, m in enumerate(p["thresholds_msun"]):
            a, b = [
                {s: runs[pre + label][f"z{z:g}"][i] for s, label in repeated.items()}
                for pre in ("", "repeat_")
            ]
            controls.append(dict(z=z, mass=m, seed=SEEDS[0], **trial(p, a, b)))
    return dict(
        sources_sha=sha(SOURCES),
        pilot_sha=sha(PILOT_SOURCES),
        runs=runs,
        hardware=controls,
        **compare(p, records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    result = report()
    write_json(OUTPUT / "qa/halo_volume.json", result)
    for t in result["thresholds"]:
        print(
            t["z"], t["mass"], {k: v["checks"]["abundance"]["decision"] for k, v in t["comparisons"].items()}
        )
