"""Pack a fixed slice of each final run and replay its stored physical likelihood."""
import argparse
import json
from pathlib import Path

import numpy as np

from products import INPUTS, OUTPUT, QA, sha, write_json
from pl_limit import WIDTH
from resample import setup, Target

NAME = "p0_checkpoints.npz"


def paths():
    def read(name):
        return json.loads((QA / ("p0_" + name + ".json")).read_text())

    for name, d in read("matched")["targets"].items():
        yield "pt" if name == "D0" else "ptlong", name, d["production"]
    for name, d in read("horizons")["targets"].items():
        for group in ("exchange", "exchange_v4"):
            yield group, name, d[group]
    for name in ("projected", "v4"):
        for arm, d in read("tail_" + name)["arms"].items():
            if name == "projected":
                group = {"full": "brfull", "mid": "brmid", "tail": "dense_tail"}[arm]
            else:
                group = "old" + arm
            yield group, "bt3", d


def freeze(root):
    data = {}
    for group, key, d in paths():
        path = root / group / (key + ".npz")
        if sha(path) != d["sha256"]:
            raise ValueError("Unexpected draw archive")
        tag = group + "_" + key
        with np.load(path) as a:
            # Eight evenly spaced retained steps per ensemble, cycling walkers.
            x = a["chain"]
            i = np.linspace(0, len(x) - 1, 8, dtype=int)
            j = np.arange(8) % x.shape[2]
            data[tag + "_x"] = x[i, :, j].reshape(-1, 10)
            data[tag + "_logp"] = a["logp"][i, :, j].ravel()
    np.savez_compressed(INPUTS / NAME, **data)


def replay():
    models = {w: setup("cpu", w) for w in (0.0, WIDTH)}
    records = {}
    with np.load(INPUTS / NAME) as inputs:
        for group, key, d in paths():
            tag = group + "_" + key
            t = Target(models[d["width"]], key)
            x, logp = inputs[tag + "_x"], inputs[tag + "_logp"]
            if x.shape != (16, 10) or logp.shape != (16,):
                raise ValueError("Unexpected checkpoint dimensions")
            actual = t.scores(t.unit(x))[:, 1:].sum(1)
            diff = abs(actual - logp)
            if not np.isfinite(diff).all() or diff.max() > 0.01:
                raise ValueError(f"Checkpoint mismatch for {tag} ({diff.max()})")
            records[tag] = dict(
                width=d["width"], archive_sha256=d["sha256"], n=len(x), max_abs_logL_delta=float(diff.max())
            )
    return dict(sha256=sha(INPUTS / NAME), runs=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    result = replay()
    write_json(OUTPUT / "qa/p0_checkpoints.json", result)
    print(len(result["runs"]), max(x["max_abs_logL_delta"] for x in result["runs"].values()))
