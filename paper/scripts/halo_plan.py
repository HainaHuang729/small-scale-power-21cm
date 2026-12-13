"""Common fixed-sigma8 linear spectra and phase-matched particle pilot."""
import argparse
import numpy as np

from compute_10d_dual_prior import H_COSMO, NS_PL, OMM, OMB, NORM_CALC, log10_pk_ratio
from products import INPUTS, sha, write_json

PLAN = INPUTS / "halo_plan.json"
CONFIRM = INPUTS / "halo_confirm.json"
SPECTRA = INPUTS / "halo_power.npz"
SEEDS = (2026121341, 2026121342)
GRIDS = (192, 256)
SHAPES = ("PL", "BT10")


def tables():
    k = np.unique(np.r_[np.geomspace(1.0e-6, 1000.0, 8192), 10.0])
    pl = NORM_CALC.pl_mpc3(k) * H_COSMO**3
    ratio = 10 ** log10_pk_ratio(k, np.array([10.0]), np.array([2.5]))[0]
    return dict(k_h_mpc=k, PL=pl, BT10=pl * ratio)


def design():
    cases = []

    def add(seed, n, s, cut):
        cases.append(dict(label=f"{s}_s{seed%100}_n{n}_k{cut}", seed=seed, grid=n, shape=s, cutoff=cut))

    for seed in SEEDS:
        for n in GRIDS:
            for s in SHAPES:
                add(seed, n, s, 80)
    for s in SHAPES:
        add(SEEDS[0], 192, s, 40)
    return dict(
        power_sha=sha(SPECTRA),
        h=H_COSMO,
        om=OMM,
        ob=OMB,
        ns=NS_PL,
        sigma8=0.815,
        length_hmpc=4.0,
        z_initial=149.0,
        redshifts=[10.0, 8.0],
        min_group=32,
        link_ratio=0.2,
        thresholds_msun=[1e8, 3e8, 1e9],
        cells=4,
        pm=256,
        cases=cases,
    )


def confirmation():
    """Complete the 40 h/Mpc controls after the initial cutoff contrast."""
    p = design()
    cases = [
        dict(c, label=c["label"].replace("_k80", "_k40"), cutoff=40)
        for c in p["cases"]
        if c["cutoff"] == 80 and (c["seed"], c["grid"]) != (SEEDS[0], GRIDS[0])
    ]
    return dict(p, cases=cases, pilot=sha(PLAN))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true")
    if parser.parse_args().confirm:
        write_json(CONFIRM, confirmation())
    else:
        np.savez_compressed(SPECTRA, **tables())
        write_json(PLAN, design())
