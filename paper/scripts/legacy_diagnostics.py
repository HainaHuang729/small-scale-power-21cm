"""Audit the separate 4D, 6D and fixed-shape 8D chains used in the corner panel."""
import argparse
import json
from pathlib import Path

import numpy as np

from chain_diagnostics import ess, rank_normal, split_rhat
from compute_10d_dual_prior import PARAM_NAMES
from freeze_plots import CORNER
from products import CHAINS, INPUTS, OUTPUT, checked, sha, write_json


def run(chains):
    hashes = json.loads((INPUTS / "plot_sources.json").read_text())
    checked(chains, {f: hashes[f] for f, _ in CORNER.values()})
    out = {}
    for tag, (filename, indices) in CORNER.items():
        with np.load(chains / filename) as f:
            burn, thin, steps = [int(f[k]) for k in ("burnin", "thin", "step")]
            a = f["chain"]
        if (
            a.ndim != 4
            or a.shape[1:3] != (2, 64)
            or not np.isfinite(a).all()
            or steps != len(a) * thin
            or burn % thin
            or not 0 <= burn < steps
        ):
            raise ValueError(f"Invalid chain {filename}")
        fields = {}
        order = [0, 1, 4, 5] if tag == "lf" else [0, 1, 4, 5, 2, 3] if tag == "non21" else range(8)
        for j, i in enumerate(order):
            x = a[burn // thin :, ..., j]
            r, folded = split_rhat(x.mean(axis=2))
            bulk, iat = ess(rank_normal(x))
            tails = [ess((x <= q).astype(float))[0] for q in np.quantile(x, [0.05, 0.95])]
            fields[PARAM_NAMES[i]] = dict(
                rank_rhat=r,
                folded_rhat=folded,
                bulk_ess=bulk,
                iat=iat,
                tail_ess=min(tails) if all(tails) else None,
            )
        out[tag] = dict(
            file=filename,
            sha256=sha(chains / filename),
            burnin=burn,
            thin=thin,
            shape=list(a.shape),
            shown_columns=indices,
            params=fields,
            max_Rhat=max(max(v["rank_rhat"], v["folded_rhat"]) for v in fields.values()),
            status="Legacy comparison only. No v4 gate or free-spectrum inference.",
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chains", type=Path, default=CHAINS)
    args = parser.parse_args()
    write_json(OUTPUT / "qa/legacy_diagnostics.json", run(args.chains))
