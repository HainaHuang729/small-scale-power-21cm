"""Reduce the ordered archives and atlas to the exact numerical inputs of the paper figures."""
import argparse
import json
from pathlib import Path
import zlib

import numpy as np

from draw_fig4_park_corner import PARAM_SPECS, _smooth_1d
from compute_10d_dual_prior import SPECS
from products import INPUTS, checked, sha, write_json
from style_prd import hpd_levels_2d

CORNER = {
    "lf": ("pl_lf_only_chain.npz", [0, 1, 2, 3]),
    "non21": ("pl_lf_tau_xhi_chain.npz", [0, 1, 2, 3, 4, 5]),
    "pl21": ("hera272_pl_kp10_ms0p968_80k_chain.npz", [0, 1, 4, 5, 2, 3]),
    "bt10": ("hera272_bt_kp10_ms2p5_80k_chain.npz", [0, 1, 4, 5, 2, 3]),
}


def contours(chains):
    corner, kpms = {}, {}

    def load(path):
        with np.load(path) as d:
            x = d["chain"][int(d["burnin"]) // int(d["thin"]) :]
            if not x.size or not np.isfinite(x).all():
                raise ValueError(f"Missing draws in {path}")
            return x.reshape(-1, x.shape[-1])

    for tag, (name, cols) in CORNER.items():
        x = load(chains / name)[:, cols]
        for i in range(len(cols)):
            bounds = PARAM_SPECS[i][1]
            corner[f"{tag}_{i}"] = np.stack(_smooth_1d(x[:, i], *bounds))
            for j in range(i):
                density = hpd_levels_2d(
                    x[:, j],
                    x[:, i],
                    PARAM_SPECS[j][1],
                    bounds,
                    bins=34 if tag in ("lf", "non21") else 36,
                    sigma=1.1,
                )
                for a, arr in enumerate(density):
                    corner[f"{tag}_{i}_{j}_{a}"] = arr
    for tag, name, *_ in SPECS:
        x = load(chains / name)
        kpms[tag + "_sha256"] = sha(chains / name)
        for prior, w in [("log", None), ("linear", x[:, 8])]:
            density = hpd_levels_2d(
                np.log10(x[:, 8]),
                x[:, 9],
                (0.0, np.log10(30.0)),
                (0.5, 4.0),
                bins=60,
                sigma=2.20,
                weights=w,
            )
            for a, arr in enumerate(density):
                kpms[f"{tag}_{prior}_{a}"] = arr
    return corner, kpms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chains", type=Path, required=True)
    parser.add_argument("--atlas", type=Path, required=True, help="Original atlas-data directory")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    hashes = json.loads((INPUTS / "chains.json").read_text())["sha256"]
    checked(a.chains, {name: hashes[name] for _, name, *_ in SPECS})
    corner, kpms = contours(a.chains)
    provenance = {name: sha(a.chains / name) for name, _ in CORNER.values()}

    def read(name):
        path = a.atlas / name
        provenance[name] = sha(path)
        return path.read_bytes()

    idx = json.loads(read("index.json"))
    values = {"index.json": {k: idx[k] for k in ("inventory", "lf_observations")}}
    data = {}
    files = {
        "bt10": "runs/run_736b0bfde6c2",
        "bt10_4": "runs/run_95b6837f6d31",
        "bt3": "runs/run_3c8b696679a6",
    }
    first = json.loads(read(files["bt10"] + ".json"))
    files["pl"] = "pl/" + first["pl_reference"]["pl_id"]
    for tag, stem in files.items():
        rec = json.loads(read(stem + ".json"))
        brief = {k: rec[k] for k in ("summary", "luminosity_function", "ionization_history", "global")}
        if tag == "bt10":
            brief["pl_reference"] = rec["pl_reference"]
            brief["slices"] = {"redshift": rec["slices"]["redshift"]}
        values[stem + ".json"] = brief
        if tag == "bt3":
            continue
        meta = rec["slices"]
        blob = read(stem + ".slices.bin")
        for name, field, scale in [
            ("density", "density", "density"),
            ("tk", "kinetic_temperature_log10", "temperature_log10"),
            ("ts", "spin_temperature_log10", "temperature_log10"),
            ("xhii", "ionized_fraction", "ionized_fraction"),
            ("dtb", "brightness", "brightness"),
        ]:
            f = meta["binary_fields"][field + "_i16_le"]
            pixels = zlib.decompress(blob[f["offset"] : f["offset"] + f["compressed_bytes"]])
            fields = np.frombuffer(pixels, dtype="<i2").reshape(32, 256, 256)
            factor = meta[scale + "_quantization" + ("_mk" if name == "dtb" else "")]
            for target in [14] if tag == "bt10_4" else [14, 8]:
                i = np.argmin(abs(np.asarray(meta["redshift"]) - target))
                data[f"{tag}_{name}_{i}"] = fields[i].astype(float) * float(factor)
    for name, rec in values.items():
        write_json(a.out / "atlas" / name, rec)
    np.savez_compressed(a.out / "atlas/slices.npz", **data)
    np.savez_compressed(a.out / "corner.npz", **corner)
    np.savez_compressed(a.out / "kpms.npz", **kpms)
    write_json(a.out / "plot_sources.json", provenance)


if __name__ == "__main__":
    main()
