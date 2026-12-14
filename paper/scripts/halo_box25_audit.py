"""Replay the matched-mass 8 and 25 h^-1 Mpc catalogs and their force-mesh controls."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from halo_audit import check_receipt, read_catalogs
from halo_box25_plan import CHECK, PLAN25, control, design25
from halo_clustering import block_sum, measure
from halo_plan import SEEDS, SHAPES
import halo_volume_audit as volume
from halo_volume_stats import assess, changes, drift, mass_contributions, trial
from halo_worker import settings
from products import INPUTS, OUTPUT, sha, write_json

CATALOGS = INPUTS / "halo_box25_catalogs.npz"
SOURCES = INPUTS / "halo_box25_sources.json"
FOF_SHA = "65a602f5425cb16c16d43008e045aeb1f3490f8baae19926156f4d75ab158f79"


def large_shells(seed, spec):
    """Independently reconstruct the 25-box weights using the original 4-box draw.

    Transform two dimensions at a time to avoid two additional 640-cubed arrays.
    Every common index 25j comes from the pilot coefficient at 4j via 8j.
    """
    n = spec["large_base"]
    rng = np.random.default_rng(seed + spec["large_offset"])
    f = np.empty((n, n, n // 2 + 1), complex)
    for i in range(0, n, 8):
        chunk = f[i : i + 8]
        noise = rng.standard_normal((len(chunk), n, n))
        chunk[:] = np.fft.rfftn(noise, axes=(1, 2), norm="ortho")
    for j in range(0, n, 8):
        chunk = f[:, j : j + 8]
        chunk[:] = np.fft.fft(chunk, axis=0, norm="ortho")
    base = spec["pilot_base"]
    original = np.random.default_rng(seed).standard_normal((base,) * 3)
    pilot = np.fft.rfftn(original, norm="ortho")
    y = np.rint(np.fft.fftfreq(n) * n).astype(int)
    z = np.arange(n // 2 + 1)
    yz = y[:, None] ** 2 + z[None, :] ** 2
    shared = (y[:, None] % 25 == 0) & (z[None, :] % 25 == 0)
    limit = (25 * spec["shared_cutoff"] / (2 * np.pi)) ** 2
    counts = np.zeros(3 * (n // 2) ** 2 + 1)
    for x in y:
        q = x**2 + yz
        if x % 25 == 0:
            j, k = np.nonzero(shared & (q <= limit))
            f[x, j, k] = pilot[4 * x // 25, 4 * y[j] // 25, 4 * k // 25]
        weights = np.abs(f[x]) ** 2
        weights[:, 1:-1] *= 2
        hist = np.bincount(q.ravel(), weights=weights.ravel())
        counts[: len(hist)] += hist
    return counts


def reference(p):
    """Rebin the earlier 384^3 catalogs to 0.25 Mpc/h to compare at equal smoothing."""
    raw = json.loads(volume.SOURCES.read_text())
    if (
        raw["plan"] != p["reference"]
        or raw["catalogs"] != sha(volume.CATALOGS)
        or json.loads(volume.VOLUME.read_text()) != volume.experiment()
    ):
        raise ValueError("Mismatched 8-box reference")
    cases = [c for c in volume.experiment()["cases"] if c["grid"] == 384 and c["cutoff"] == 80]
    runs, anchors = {}, {}
    with np.load(volume.CATALOGS) as archive:
        for c in cases:
            label = c["label"]
            r = raw["runs"][label]
            anchors[c["seed"], c["shape"]] = r
            spec = settings(p, dict(c, pm=512))
            runs[label] = dict(case=c)
            for z in p["redshifts"]:
                key = f"z{z:g}"
                data = {k: archive[f"{label}_{key}_{k}"] for k in volume.FIELDS}
                data["centers"] //= 2
                data["matter"] = block_sum(data["matter"].reshape((64,) * 3), spec["analysis_mesh"]).ravel()
                data["bound"] = data["bound"][1:]
                runs[label][key] = measure(spec, c, r, data)
    return runs, anchors


def plan():
    p = json.loads(PLAN25.read_text())
    check = json.loads(CHECK.read_text())
    if p != design25() or check != control():
        raise ValueError("Unexpected run plan")
    return dict(p, cases=p["cases"] + check["cases"])


def validate(p, receipts, catalogs):
    expected = {c["label"]: c for c in p["cases"]}
    if p != plan() or set(receipts) != set(expected):
        raise ValueError("Incomplete or mismatched box comparison")
    fields = {f"{label}_z{z:g}_{k}" for label in expected for z in p["redshifts"] for k in volume.FIELDS}
    if set(catalogs) != fields:
        raise ValueError("Incomplete box snapshots")
    baseline, anchors = reference(p)
    runs, draws = {}, {}
    controls = {c["label"] for c in control()["cases"]}
    for seed in SEEDS:
        hist = {8: volume.shells(seed, p["nested"])[8], 25: large_shells(seed, p["nested"])}
        for label, c in expected.items():
            if c["seed"] != seed:
                continue
            side = c["side"]
            r = receipts[label]
            src = r["inputs"]
            anchor = anchors[seed, c["shape"]]
            if src["fof"] != FOF_SHA or any(
                src[k] != anchor["inputs"][k] for k in ("icu", "gravity", "icu_sources")
            ):
                raise ValueError("Different simulator or group finder")
            if r["growth"] != anchor["growth"]:
                raise ValueError("Inconsistent growth")
            if side == 8 and src["modes"] != anchor["inputs"]["modes"]:
                raise ValueError("Changed reference modes")
            for k in ("modes", "noise"):
                if not src[k] or draws.setdefault((side, seed, k), src[k]) != src[k]:
                    raise ValueError("Mismatched Gaussian fields")
            spec = settings(p, c)
            initial = volume.initial_from_shells(
                hist[side], side, c["shape"], c["cutoff"], r["growth"]["D1"], p["h"], side
            )
            check_receipt(spec, c, r, sha(CHECK if label in controls else PLAN25), initial)
            runs[label] = dict(initial=initial)
            for z in p["redshifts"]:
                key = f"z{z:g}"
                if label in controls:
                    match = src[f"membership_{key}"]
                    if len(match["inline"]) != 64 or match["inline"] != match["offline"]:
                        raise ValueError("Different particle memberships")
                data = {k: catalogs[f"{label}_{key}_{k}"] for k in volume.FIELDS}
                runs[label][key] = measure(spec, c, r, data)
    if len(set(draws.values())) != len(draws):
        raise ValueError("Seeds or volumes reused a field")
    return runs, baseline


# Each arm gives side in Mpc/h, particle grid and force mesh.
LARGE = (25, 750, 512)
FINE = (8, 240, 256)
COARSE = (8, 240, 128)
BRIDGE = (8, 240, 512)
ARCHIVE = (8, 384, 512)
CONTRASTS = {
    "volume_256": (FINE, LARGE),
    "volume_128": (COARSE, LARGE),
    "force_mesh": (COARSE, FINE),
    "force_mesh_512": (FINE, BRIDGE),
    "resolution": (BRIDGE, ARCHIVE),
}


def compare(p, runs, baseline):
    """Separate physical-band comparisons from the new long modes present only at L=25."""
    indexed = {}
    for c in p["cases"]:
        arm = c["side"], c["grid"], c["pm"]
        indexed[arm, c["seed"], c["shape"]] = runs[c["label"]]
    for run in baseline.values():
        c = run["case"]
        indexed[ARCHIVE, c["seed"], c["shape"]] = run

    results, decomposition = [], []
    for z in p["redshifts"]:
        for seed in SEEDS:
            for shape in SHAPES:
                for name in ("volume_256", "volume_128"):
                    a, b = [indexed[arm, seed, shape][f"z{z:g}"] for arm in CONTRASTS[name]]
                    decomposition.append(
                        dict(z=z, seed=seed, shape=shape, comparison=name, **mass_contributions(a, b))
                    )
        for i, m in enumerate(p["thresholds_msun"]):

            def select(arm, seed):
                pair = {s: indexed[arm, seed, s][f"z{z:g}"][i] for s in SHAPES}
                if any(row["mass"] != m for row in pair.values()):
                    raise ValueError("Unmatched mass cuts")
                return pair

            tests = {}
            for name, (start, end) in CONTRASTS.items():
                trials = [
                    dict(seed=seed, **trial(p, select(start, seed), select(end, seed))) for seed in SEEDS
                ]
                tests[name] = dict(start=start, end=end, checks=assess(p, trials), trials=trials)

            long_band = []
            for seed in SEEDS:
                pair = select(LARGE, seed)
                fine, coarse = [
                    [pair[s][mesh]["long"]["bias"] for s in SHAPES] for mesh in ("fine", "coarse")
                ]
                mesh_change = drift([changes(fine, coarse)])
                resolved = all(
                    r["particles_at_cut"] >= p["min_particles"] and r["halos"] >= p["min_halos"]
                    for r in pair.values()
                )
                long_band.append(
                    dict(
                        seed=seed,
                        PL=fine[0],
                        BT10=fine[1],
                        enhancement=fine[1] / fine[0] if fine[0] and fine[1] is not None else None,
                        mesh_change=mesh_change,
                        usable=resolved and mesh_change is not None and mesh_change <= p["tolerance"],
                    )
                )
            results.append(dict(z=z, mass=m, comparisons=tests, long_band=long_band))
    return dict(thresholds=results, mass_edges=p["thresholds_msun"], volume_mass_contributions=decomposition)


def freeze(root):
    p = plan()
    receipts, catalogs = read_catalogs(root, p)
    validate(p, receipts, catalogs)
    with tempfile.TemporaryDirectory(dir=INPUTS) as tmp:
        archive = Path(tmp) / CATALOGS.name
        np.savez_compressed(archive, **catalogs)
        manifest = Path(tmp) / SOURCES.name
        write_json(
            manifest,
            dict(
                plan=sha(PLAN25),
                check=sha(CHECK),
                catalogs=sha(archive),
                reference=sha(volume.SOURCES),
                runs=receipts,
            ),
        )
        archive.replace(CATALOGS)
        manifest.replace(SOURCES)


def report():
    p = plan()
    raw = json.loads(SOURCES.read_text())
    if (
        raw["plan"] != sha(PLAN25)
        or raw["check"] != sha(CHECK)
        or raw["catalogs"] != sha(CATALOGS)
        or raw["reference"] != sha(volume.SOURCES)
    ):
        raise ValueError("Changed box comparison inputs")
    with np.load(CATALOGS) as archive:
        runs, baseline = validate(p, raw["runs"], archive)
    return dict(sources_sha=sha(SOURCES), runs=runs, reference=baseline, **compare(p, runs, baseline))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    result = report()
    write_json(OUTPUT / "qa/halo_box25.json", result)
    for t in result["thresholds"]:
        print(
            t["z"], t["mass"], {k: v["checks"]["abundance"]["decision"] for k, v in t["comparisons"].items()}
        )
