"""Convert trusted, hash-verified training checkpoints into pickle-free inference arrays."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from products import PAPER, checked


def convert(source, dest):
    files = json.loads((PAPER / "artifacts.json").read_text())["training_checkpoints"]
    checked(source, files)
    arrays = {}
    for prefix, name in (("ft", "mf10d_ft_8seed_v4.pt"), ("j", "psx_emu_v1_8seed.pt")):
        model = torch.load(source / name, map_location="cpu", weights_only=False)
        if len(model["states"]) != 8:
            raise ValueError("Unexpected ensemble size")
        if prefix == "ft":
            for key in ("floor", "gamma_ft", "oof_bin_floor"):
                arrays[key] = np.asarray(model[key])
        for key in ("xm", "xs", "ym", "ys") if prefix == "ft" else ("xm", "xs", "hm", "hs"):
            arrays[prefix + "_" + key] = np.asarray(model[key])
        for i, state in enumerate(model["states"]):
            for key, value in state.items():
                if prefix == "ft" or key.startswith(("ps.enc.", "xhi.")):
                    arrays[f"{prefix}{i}_{key}"] = value.detach().numpy()
    np.savez_compressed(dest, **arrays)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    convert(args.models, args.out)
