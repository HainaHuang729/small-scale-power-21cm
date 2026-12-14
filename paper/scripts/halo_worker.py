"""Generate band-limited ICU particles, evolve with gravityCU and reduce GPU FoF labels."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from scipy import fft

from products import INPUTS, sha, write_json

PLAN = INPUTS / "halo_plan.json"
POWER = INPUTS / "halo_power.npz"


def settings(plan, case):
    if "nested" not in plan:
        return plan
    side = case["side"]
    return dict(
        plan,
        length_hmpc=float(side),
        cells=side,
        pm=case["pm"] if "pm" in case else plan["pm_per_hmpc"] * side,
        analysis_mesh=plan["mesh_per_hmpc"] * side,
    )


def draw(seed, base):
    w = np.random.default_rng(seed).standard_normal((base,) * 3)
    return fft.rfftn(w, norm="ortho")


def nested_draw(seed, length, params):
    """Use the pilot draw on common physical modes and fresh independent modes elsewhere."""
    if length == 25:
        # 8 and 25 are coprime. Shared physical k = 2 pi j means indices 8j and 25j.
        r = params["shared_cutoff"] / (2 * np.pi)
        if 2 * r >= min(params["base"] / 8, params["large_base"] / 25):
            raise ValueError("Common modes overlap the Nyquist plane")
        m = np.arange(-int(r), int(r) + 1)
        z = np.arange(int(r) + 1)
        q2 = m[:, None, None] ** 2 + m[None, :, None] ** 2 + z[None, None, :] ** 2
        small = nested_draw(seed, 8, params)[np.ix_(8 * m, 8 * m, 8 * z)]
        f = draw(seed + params["large_offset"], params["large_base"])
        idx = np.ix_(25 * m, 25 * m, 25 * z)
        f[idx] = np.where(q2 <= r**2, small, f[idx])
        return f
    if length not in (4, 8):
        raise ValueError("Unsupported side")
    base = params["base"]
    r = params["shared_cutoff"] * 4 / (2 * np.pi)
    if 2 * r >= min(params["pilot_base"], base // 2):
        raise ValueError("Common modes overlap the Nyquist plane")
    f = draw(seed + params["offset"], base)
    m = np.arange(-int(r), int(r) + 1)
    z = np.arange(int(r) + 1)
    q2 = m[:, None, None] ** 2 + m[None, :, None] ** 2 + z[None, None, :] ** 2
    low = draw(seed, params["pilot_base"])[np.ix_(m, m, z)]
    idx = np.ix_(2 * m, 2 * m, 2 * z)
    f[idx] = np.where(q2 <= r**2, low, f[idx])
    return f if length == 8 else f[::2, ::2, ::2]


def noise(seed, n, cutoff, length, base=128, nested=None):
    """Draw on a common Fourier lattice and zero-pad without rescaling retained modes."""
    radius = cutoff * length / (2 * np.pi)
    if nested:
        base = nested["large_base"] if length == 25 else nested["base"] * length / 8
    if not 0 < radius < min(base, n) / 2:
        raise ValueError("Band must fit both grids")
    f = nested_draw(seed, length, nested) if nested else draw(seed, base)
    m = np.arange(-int(radius), int(radius) + 1)
    z = np.arange(int(radius) + 1)
    q2 = m[:, None, None] ** 2 + m[None, :, None] ** 2 + z[None, None, :] ** 2
    part = f[np.ix_(m, m, z)]
    part[(q2 > radius**2) | (q2 == 0)] = 0
    a = np.zeros((n, n, n // 2 + 1), complex)
    a[np.ix_(m, m, z)] = part
    return fft.irfftn(a, s=(n,) * 3, norm="ortho"), part


def config(p, c, tmp):
    return f"""[setup]
grid_res = {c["grid"]}
box_mpc = {p["length_hmpc"]/p["h"]}
z_start = {p["z_initial"]}
lpt_order = 2
dealias = phase4
precision = fp64
[cosmology]
h = {p["h"]}
omega_m = {p["om"]}
omega_b = {p["ob"]}
omega_de = {1-p["om"]}
n_s = {p["ns"]}
sigma_8 = {p["sigma8"]}
transfer = tabulated
pk_file = {tmp}/power.txt
pk_z = 0
pk_k_in_h_mpc = yes
pk_p_in_mpc3_h3 = yes
[random]
seed = {c["seed"]}
do_fixing = no
do_inversion = no
[output]
output_format = gravitycu
output_prefix = {tmp}/ic
diag_json = {tmp}/ic.json
"""


def cells(pos, length, g):
    indices = np.floor(pos * (g / length)).astype(np.int32) % g
    return (indices[:, 0] * g + indices[:, 1]) * g + indices[:, 2]


def reduce_snapshot(path, z, p, c, mp):
    fof = Path(str(path) + ".fof.bin")
    with path.open("rb") as f:
        n, length, a = struct.unpack("<Q2d", f.read(24))
    with fof.open("rb") as f:
        count, ng, largest, minimum, box, scale, link = struct.unpack("<4Q3d", f.read(56))
    if n != c["grid"] ** 3 or count != n or minimum != p["min_group"] or fof.stat().st_size != 56 + n * 8:
        raise ValueError("Snapshot header or FoF length mismatch")
    np.testing.assert_allclose(
        [box, length, scale, a, link],
        [length, p["length_hmpc"] / p["h"], a, 1 / (1 + z), p["link_ratio"] * length / c["grid"]],
        rtol=1e-7,
    )
    pos = np.memmap(path, mode="r", dtype="<f8", offset=24, shape=(n, 3))
    ids = np.memmap(fof, mode="r", dtype="<i8", offset=56, shape=(n,))
    if not np.isfinite(pos).all() or ((ids != 2147483647) & ((ids < 1) | (ids > ng))).any():
        raise ValueError("Invalid FoF membership or position")
    valid = ids != 2147483647
    group = ids[valid] - 1
    sizes = np.bincount(group, minlength=ng)
    if (sizes < minimum).any() or sizes.max(initial=0) != largest:
        raise ValueError("Inconsistent group counts")
    # Circular center per coordinate avoids splitting periodic groups across the box boundary.
    centers = np.empty((ng, 3))
    for j in range(3):
        angle = pos[valid, j] * (2 * np.pi / length)
        center = np.arctan2(np.bincount(group, np.sin(angle)), np.bincount(group, np.cos(angle)))
        centers[:, j] = np.mod(center / (2 * np.pi), 1) * length
    g = p["cells"]
    cell = cells(pos, length, g)
    particles = np.bincount(cell, minlength=g**3)
    bound = np.stack(
        [np.bincount(cell[valid][sizes[group] * mp >= m], minlength=g**3) for m in p["thresholds_msun"]]
    )
    result = dict(sizes=sizes, centers=centers, particles=particles, bound=bound)
    if "analysis_mesh" in p:
        mesh = p["analysis_mesh"]
        if not g <= mesh <= 256 or mesh % g:
            raise ValueError("The analysis mesh must refine the cell grid")
        counts = np.zeros(mesh**3, dtype=np.int64)
        for start in range(0, n, 2**20):
            labels = cells(pos[start : start + 2**20], length, mesh)
            counts += np.bincount(labels, minlength=mesh**3)
        result["matter"] = counts
        result["centers"] = (np.floor(centers * (mesh / length)) % mesh).astype(np.uint8)
    return result


def run(plan, index, icu, gravity, out, tmp, smoke):
    p = json.loads(plan.read_text())
    if sha(POWER) != p["power_sha"]:
        raise ValueError("Wrong linear spectrum")
    c = p["cases"][index]
    p = settings(p, c)
    if smoke:
        cutoff = 6 if p["length_hmpc"] == 25 else (20 if "nested" in p else 32)
        c = dict(c, label="smoke", grid=64, cutoff=cutoff)
        p["pm"] = 64
    folder = out / c["label"]
    folder.mkdir(parents=True, exist_ok=False)
    w, modes = noise(c["seed"], c["grid"], c["cutoff"], p["length_hmpc"], nested=p.get("nested"))
    w.tofile(tmp / "wn.bin")
    modes.tofile(tmp / "modes.bin")
    del w, modes
    with np.load(POWER) as f:
        np.savetxt(tmp / "power.txt", np.column_stack([f["k_h_mpc"], f[c["shape"]]]))
    (tmp / "setup.ini").write_text(config(p, c, tmp))
    subprocess.run(
        [
            icu,
            "--config",
            tmp / "setup.ini",
            "--white-noise",
            tmp / "wn.bin",
            "--backend",
            "cpu",
            "--threads",
            os.getenv("OMP_NUM_THREADS", "8"),
        ],
        check=True,
    )
    diag = json.loads((tmp / "ic.json").read_text())
    with (tmp / "ic.bin").open("rb") as f:
        n, box, a, eps = struct.unpack("<Q3d", f.read(32))
    mp = diag["particle_mass_1e10msun"] * 1e10
    if n != c["grid"] ** 3 or diag["n_particles"] != n or diag["lpt_order"] != 2:
        raise ValueError("Unexpected IC header")
    np.testing.assert_allclose(
        [box, a, eps, mp],
        [
            p["length_hmpc"] / p["h"],
            1 / (1 + p["z_initial"]),
            box * 0.03 / c["grid"],
            2.77537e11 * p["h"] ** 2 * p["om"] * box**3 / n,
        ],
        rtol=5e-4,
    )
    inputs = dict(
        plan=sha(plan),
        spectrum=sha(POWER),
        icu=sha(icu),
        gravity=sha(gravity),
        icu_sources=sha(icu.parent / "sources.sha256"),
        modes=sha(tmp / "modes.bin"),
        noise=sha(tmp / "wn.bin"),
    )
    offline = "offline_slabs" in p
    if offline:
        library = gravity.with_name("grav_cuda_fof.so")
        inputs["fof"] = sha(library)
    z0, z1 = p["redshifts"]
    env = dict(
        os.environ,
        GRAV_NUM_GPUS=str(c.get("gpus", 1)),
        GRAV_PM_GRID=str(p["pm"]),
        GRAV_DOMAIN_MODE="1d_slab",
        GRAV_DYNAMIC_PM="1",
        GRAV_LAZY_TREE="1",
        GRAV_SPLIT_FORCE="1",
        GRAV_RUN_FOF="0" if offline and not p.get("check_fof") else "1",
        GRAV_FOF_LINK_RATIO=str(p["link_ratio"]),
        GRAV_FOF_MIN_SIZE=str(p["min_group"]),
        GRAV_COSMO_H0=str(100 * p["h"]),
        GRAV_COSMO_OMEGA_M=str(p["om"]),
        GRAV_COSMO_OMEGA_DE=str(1 - p["om"]),
        GRAV_G="43.0092",
        GRAV_OUTPUT_SCALES=str(1 / (1 + z0)),
        GRAV_OUTPUT_PREFIX=str(tmp / "snap"),
    )
    print("IC", c, mp, diag["stats"], flush=True)
    proc = subprocess.run(
        [gravity, tmp / "ic.bin", tmp / "final.bin", str(1 / (1 + z1))],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
    )
    print(proc.stdout[-1200:], flush=True)
    proc.check_returncode()
    sanity = [json.loads(line[7:]) for line in proc.stdout.splitlines() if line.startswith("SANITY ")]
    if not sanity or any(s["particles"] != n or s["bad_count"] != 0 for s in sanity):
        raise ValueError("Failed gravityCU particle sanity check")
    data = {}
    for z, file in [(z0, "snap_0000.bin"), (z1, "final.bin")]:
        if offline:
            from halo_offline import find_groups

            match = find_groups(library, tmp / file, p, c, z)
            if match:
                inputs[f"membership_z{z:g}"] = match
        d = reduce_snapshot(tmp / file, z, p, c, mp)
        data.update({f"z{z:g}_{key}": v for key, v in d.items()})
        print("FoF", z, len(d["sizes"]), d["sizes"].sum(), flush=True)
    np.savez_compressed(folder / "catalog.npz", **data)
    write_json(
        folder / "receipt.json",
        dict(
            case=c,
            inputs=inputs,
            job=os.getenv("SLURM_JOB_ID"),
            particle_mass=mp,
            box=box,
            eps=eps,
            stats=diag["stats"],
            sanity=sanity[-1],
            growth=diag["growth"],
            catalog=sha(folder / "catalog.npz"),
            smoke=smoke,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--icu", type=Path, required=True)
    p.add_argument("--gravity", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--confirm", action="store_true")
    source.add_argument("--volume", action="store_true")
    source.add_argument("--box25", action="store_true")
    source.add_argument("--box25-check", action="store_true")
    a = p.parse_args()
    plan = INPUTS / "halo_confirm.json" if a.confirm else PLAN
    if a.volume:
        plan = INPUTS / "halo_volume_plan.json"
    if a.box25:
        plan = INPUTS / "halo_box25_plan.json"
    if a.box25_check:
        plan = INPUTS / "halo_box25_check.json"
    with tempfile.TemporaryDirectory(
        prefix="ssp21_halo_", dir=os.getenv("SLURM_TMPDIR", "/var/tmp")
    ) as scratch:
        run(plan, a.index, a.icu, a.gravity, a.out, Path(scratch), a.smoke)
