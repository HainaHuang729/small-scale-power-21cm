"""Pair the 4 and 8 h^-1 Mpc boxes on their common Fourier lattice."""
import json

from halo_plan import PLAN, SEEDS, SHAPES, design
from products import INPUTS, sha, write_json

VOLUME = INPUTS / "halo_volume_plan.json"
CUTOFFS = (40, 80, 120)
LARGE_GRIDS = (384, 432)
PILOT_SOURCES = INPUTS / "halo_sources.json"


def experiment():
    p = design()
    if json.loads(PLAN.read_text()) != p:
        raise ValueError("The pilot inputs changed")
    cases = []
    for side, n, cuts in (
        (8, LARGE_GRIDS[0], (80, 120, 40)),
        (8, LARGE_GRIDS[1], (80, 120)),
        (4, 192, (120,)),
        (4, 256, (120,)),
    ):
        for cut in cuts:
            for seed in SEEDS:
                for model in SHAPES:
                    cases.append(
                        dict(
                            label=f"L{side}_{model}_s{seed%100}_n{n}_k{cut}",
                            side=side,
                            seed=seed,
                            grid=n,
                            cutoff=cut,
                            shape=model,
                        )
                    )
    for k in ("length_hmpc", "cells", "pm"):
        del p[k]
    return dict(
        p,
        cases=cases,
        pilot=sha(PILOT_SOURCES),
        nested=dict(base=320, offset=20, shared_cutoff=80, pilot_base=128),
        pm_per_hmpc=64,
        mesh_per_hmpc=8,
        tolerance=0.10,
        min_halos=20,
        min_particles=64,
    )


if __name__ == "__main__":
    write_json(VOLUME, experiment())
