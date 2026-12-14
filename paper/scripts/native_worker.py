"""Run one family on an allocated GPU with the original blind-suite 21cmFAST backend."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

PINS = {
    "worker": "16945cac0b3554b020708d381125143321ae99cf0cf57ec5c481844a75a06fe7",
    "point_config.json": "51150e3a86a562e0e60aa3eb1cf62ebe212ee1dd3c2a789df861c76237bcecf4",
    "build.py": "34d8faef4ff191cd14acd357dd371076125622dd0efdf75e5bff658652386208",
    "run_large_lightcone.py": "a587fc897e3ee30d39803457f40664a6fe3e696f975c186f4661e2a5cd6d65d7",
    "gk61_rule.py": "0e72d2358d71058f7d1e8767b00a375d52475818a165562ff129ac0d9edd8c79",
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def record_thermal(runner):
    """Only extend the pinned worker's existing output callback and archive."""
    text = runner.read_text()
    changes = {
        "    _callback.append((float(c.redshift), p, l, xh))": """    means = tuple(float(np.mean(field, dtype=np.float64)) for field in
                  (c.Tk_box, c.Ts_box, c.brightness_temp, c.x_e_box))
    _callback.append((float(c.redshift), p, l, xh, *means))""",
        "    coeval_xH=cx,": """    coeval_xH=cx,
    thermal=np.asarray([v[4:] for v in _callback], dtype=float)[order],
    thermal_fields=np.asarray(["Tk_K","Ts_K","Tb_mK","xe"]),""",
    }
    for before, after in changes.items():
        if text.count(before) != 1:
            raise ValueError("Unexpected coeval callback")
        text = text.replace(before, after)
    runner.write_text(text)


def run(plan, out, index, slots, scratch):
    root = Path(os.environ["PS_GPU_ROOT"])
    stage = root / "wave6_gpu_delivery_20261121/src"
    worker = Path(os.environ["PS_BLIND_WORKER"])
    sources = {"worker": worker, "point_config.json": root / "point_config.json"}
    sources.update({name: stage / name for name in PINS if name not in sources})
    for name, path in sources.items():
        if digest(path) != PINS[name]:
            raise ValueError(f"Unexpected source for {name}")
    data = json.loads(plan.read_text())
    case = data["cases"][index]
    x = np.asarray(case["theta"])
    k = np.asarray(data["ps_k"])
    if x.shape != (10,) or k.shape != (32,) or len(set(case["seeds"])) != 2:
        raise ValueError("Invalid native plan")
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / f"source_{index:02d}.json"
    if receipt.exists() or any((out / "tasks" / f"task_{2*index+j:03d}").exists() for j in range(2)):
        raise FileExistsError("Use a fresh directory for the phase pair and its receipt")
    scratch = Path(scratch)
    build = scratch / "build"
    build.mkdir()
    env = dict(os.environ, HOME=str(scratch / "home_build"), XDG_CONFIG_HOME=str(scratch / "cfg_build"))
    subprocess.run([sys.executable, str(stage / "build.py"), str(root), str(build)], check=True, env=env)
    os.environ["PYTHONPATH"] = f"{build}/package:{stage}"
    os.environ["PS_GK61_RULE"] = str(scratch / "gk61.json")
    env.update(PYTHONPATH=os.environ["PYTHONPATH"])
    subprocess.run(
        [sys.executable, str(stage / "gk61_rule.py"), os.environ["PS_GK61_RULE"]], check=True, env=env
    )
    spec = importlib.util.spec_from_file_location("lightcone_worker", worker)
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    backend.STAGE = stage
    backend.OUT = out
    runner = scratch / "lightcone.py"
    backend.build_patched_runner_with_xhi(runner)
    if data.get("record_thermal"):
        record_thermal(runner)
    info = dict(
        plan=digest(plan),
        index=index,
        label=case["label"],
        pins=PINS,
        runner=digest(runner),
        sources={
            p.name: digest(p) for p in sorted(stage.iterdir()) if p.suffix in (".py", ".cu", ".h", ".c")
        },
        shared_objects={p.name: digest(p) for p in (build / "package").rglob("c_21cmfast*.so")},
        job=os.getenv("SLURM_JOB_ID"),
        device=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip(),
    )
    with receipt.open("x") as f:
        f.write(json.dumps(info, indent=2) + "\n")

    def simulate(phase):
        task = 2 * index + phase
        seed = case["seeds"][phase]
        path = out / "tasks" / f"task_{task:03d}"
        if path.exists():
            raise FileExistsError(f"Refusing to replace {path}")
        print("START", case["label"], seed, flush=True)
        ic = backend.generate_ic(scratch, str(task), seed, float(x[8]), float(x[9]))
        report = backend.run_single_task(runner, scratch, ic, task, x, seed, k, phase)
        with np.load(path / "spectra.npz") as a:
            np.testing.assert_array_equal(a["theta"], x)
            np.testing.assert_array_equal(a["ps_k"], k)
            if data.get("record_thermal"):
                if a["thermal"].shape != (len(a["coeval_z"]), 4) or not np.isfinite(a["thermal"]).all():
                    raise ValueError("Invalid thermal record")
            if int(a["seed"]) != seed or report["state"] != "PASSED":
                raise ValueError("Invalid native receipt")
        print("DONE", case["label"], seed, report["physics_seconds"], flush=True)

    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(simulate, [0, 1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("--slots", type=int, choices=(1, 2), default=2)
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="ssp21_lc_", dir=os.getenv("SLURM_TMPDIR", "/var/tmp")) as tmp:
        run(a.plan, a.out.resolve(), a.index, a.slots, tmp)
