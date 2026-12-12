"""Build audit records for the versioned follow-up runs from ordered arrays."""
import argparse
import json
from pathlib import Path
import numpy as np

from p0_results import K, PRIORS, QUANTILES, evaluate, projected, summarize_smc, truth, agreement
from pl_limit import WIDTH
from products import INPUTS, OUTPUT, sha, write_json
from resample import MATCHED, HORIZON


def sources():
    names = (
        "pilot.npz",
        "pilot_repeat.npz",
        "ref_bundle_v3.npz",
        "p0_controls.npz",
        "v4_inference.npz",
        "uvlf_10d_table.npz",
        "uvlf_10d_hst_jwst34_table.npz",
    )
    return {k: sha(INPUTS / k) for k in names}


def checked_run(root, folder, key, starts, width, bank=None):
    run = evaluate(root / folder / (key + ".npz"))
    if (
        run["width"] != width
        or run["initial_sha256"] != [x["sha256"] for x in starts]
        or run["initial_seeds"] != [x["seed"] for x in starts]
        or (bank is not None and run["proposal_sha256"] != bank["sha256"])
    ):
        raise ValueError("Unexpected initial population, proposal or projection")
    return run


def matched(root):
    out = dict(sources=sources(), k_h_Mpc=K.tolist(), quantiles=QUANTILES, targets={}, summary={})
    for key in MATCHED:
        starts = [summarize_smc(root / folder / (key + ".npz")) for folder in ("m1", "m2")]
        if key != "D0":
            for i, start in enumerate(starts):
                if start["parent"] != out["targets"]["D0"]["smc"][i]["sha256"]:
                    raise ValueError("Wrong D0 parent")
        short = checked_run(root, "pt", key, starts, WIDTH)
        final = short if key == "D0" else checked_run(root, "ptlong", key, starts, WIDTH)
        target = dict(smc=starts, production=final, legacy_pilots=[], smc_agreement={})
        if key != "D0":
            target["short"] = short
        out["targets"][key] = target
        true = truth(key)
        for name in ("pilot.npz", "pilot_repeat.npz"):
            with np.load(INPUTS / name) as a:
                target["legacy_pilots"].append({prior: projected(a[key], prior, true) for prior in PRIORS})
        for prior in PRIORS:
            target["smc_agreement"][prior] = agreement([a[prior] for a in starts])
            if key != "D0":
                c = final[prior]["combined"]
                d0 = out["targets"]["D0"]["production"][prior]["combined"]
                c["width_change_vs_d0"] = (
                    np.ptp(c["quantiles"], axis=1) - np.ptp(d0["quantiles"], axis=1)
                ).tolist()
    runs = [t["production"] for t in out["targets"].values()]
    out["all_stationary_pass"] = all(t["sampling_pass"] for t in runs)
    for prior in PRIORS:
        out["summary"][prior] = dict(
            max_p_gap=max(t[prior]["agreement"]["probability_gap"] for t in runs),
            max_quantile_gap_dex=max(t[prior]["agreement"]["maximum_quantile_gap_dex"] for t in runs),
            missed_combined_out_of_six=(~np.array([r[prior]["combined"]["contains"] for r in runs[1:]]))
            .sum(0)
            .tolist(),
            missed_repeats_out_of_twelve=(
                ~np.array([e["contains"] for r in runs[1:] for e in r[prior]["ensembles"]])
            )
            .sum(0)
            .tolist(),
            missed_legacy_out_of_twelve=(
                ~np.array(
                    [
                        e[prior]["contains"]
                        for k, v in out["targets"].items()
                        if k != "D0"
                        for e in v["legacy_pilots"]
                    ]
                )
            )
            .sum(0)
            .tolist(),
        )
    return out


def horizons(root):
    out = dict(sources=sources(), targets={})
    for key in HORIZON:
        smc = [summarize_smc(root / folder / (key + ".npz")) for folder in ("h1", "h2")]
        pilot = checked_run(root, "ptlong", key, smc, WIDTH)
        entry = dict(smc=smc, training_run=pilot)
        for folder, width in [("exchange_v4", 0), ("exchange", WIDTH)]:
            entry[folder] = checked_run(root, folder, key, smc, width, bank=pilot)
        out["targets"][key] = entry
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("section", choices=["matched", "horizons"])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    d = matched(args.root) if args.section == "matched" else horizons(args.root)
    if "summary" in d:
        print(d["all_stationary_pass"], json.dumps(d["summary"]))
    else:
        for key, entry in d["targets"].items():
            for k in ("exchange", "exchange_v4"):
                a = entry[k]
                print(key, k, a["sampling_pass"], a["mixing"]["max_rhat"], a["odds_precision_pass"])
    write_json(args.out or OUTPUT / "qa" / ("p0_" + args.section + ".json"), d)
