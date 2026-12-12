"""Compute unified 8-point normalized 10D posterior summary (conditional recoveries)."""
from __future__ import annotations

import json
from pathlib import Path

import argparse
import numpy as np
from compute_10d_dual_prior import ARCHIVE, summarize_chain
from chain_diagnostics import diagnostics, convergence
from products import INPUTS, QA, OUTPUT, checked, sha, write_json

BENCHMARKS = [
    (
        "rt_5_0p5",
        "RT (5, 0.5)",
        "chain_horizon_rt_5_0p5_v3_norm.npz",
        5.0,
        0.50,
        "report_horizon_rt_5_0p5_v3_norm.json",
    ),
    ("bt3_10d", "BT (3, 2.0)", "chain_mf10d_bt3_v3_norm.npz", 3.0, 2.00, "mf10d_v3_norm_mcmc_bt3.json"),
    ("pl_10d", "PL (10, 0.968)", "chain_mf10d_pl_v3_norm.npz", 10.0, 0.968, "mf10d_v3_norm_mcmc_pl.json"),
    (
        "bt_10_1p8",
        "BT (10, 1.8)",
        "chain_horizon_bt_10_1p8_v3_norm.npz",
        10.0,
        1.80,
        "report_horizon_bt_10_1p8_v3_norm.json",
    ),
    (
        "bt10_10d",
        "BT (10, 2.5)",
        "chain_mf10d_bt10_v3_norm.npz",
        10.0,
        2.50,
        "mf10d_v3_norm_mcmc_bt10.json",
    ),
    (
        "bt_15_2p5",
        "BT (15, 2.5)",
        "chain_horizon_bt_15_2p5_v3_norm.npz",
        15.0,
        2.50,
        "report_horizon_bt_15_2p5_v3_norm.json",
    ),
    (
        "bt_20_2p5",
        "BT (20, 2.5)",
        "chain_horizon_bt_20_2p5_v3_norm.npz",
        20.0,
        2.50,
        "report_horizon_bt_20_2p5_v3_norm.json",
    ),
    (
        "bt_20_3p0",
        "BT (20, 3.0)",
        "chain_horizon_bt_20_3p0_v3_norm.npz",
        20.0,
        3.00,
        "report_horizon_bt_20_3p0_v3_norm.json",
    ),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chains", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=OUTPUT / "qa")
    args = parser.parse_args()
    results, audit = aggregate(args.chains, BENCHMARKS)
    write_json(args.out / "prd_horizon_8pt_10d_summary.json", results)
    write_json(args.out / "ordered_chain_diagnostics.json", audit)
    write_json(
        args.out / "mf10d_physics_summary.json", {k: v for k, v in results.items() if k.endswith("_10d")}
    )


def aggregate(chains, benchmarks):
    hashes = json.loads((INPUTS / "chains.json").read_text())["sha256"]
    checked(chains, {name: hashes[name] for _, _, name, *_ in benchmarks})
    with np.load(INPUTS / "ref_bundle_v3.npz") as ref:
        bounds = ref["lo"], ref["hi"]
    results, audit = {}, {}
    for key, label, name, kp, ms, rep_file in benchmarks:
        path = chains / name
        report = json.loads((QA / rep_file).read_text())
        d = diagnostics(path, bounds)
        summary = summarize_chain(path, kp, ms)
        if (
            not isinstance(report.get("convergence_established"), bool)
            or report.get("likelihood_mode") != "normalized_v4_plinv_oof_bin_floor"
            or not np.isclose(d["max_Rhat"], report["max_Rhat"], atol=6e-5)
            or abs(report["p_ms_gt_0p968"] - summary["log_uniform_kp_native"]["p_ms_gt_0p968"]) > 1e-6
            or summary["n_postburn"] != report["postburn_samples"]
        ):
            raise ValueError(f"Chain/report mismatch for {key}")
        summary.update(
            label=label,
            convergence=convergence(report, d),
            report_sha256=sha(QA / rep_file),
            snr_vs_pl_272=report["snr_vs_pl_272"],
            tau_ref=report["tau_ref"],
        )
        d["chain_sha256"] = hashes[name]
        results[key], audit[key] = summary, d
        print(
            label,
            summary["convergence"]["chain_gate_pass"],
            d["max_Rhat"],
            d["log_uniform_kp_native"]["log_interval_bf_mcse"],
            flush=True,
        )
    return results, audit


if __name__ == "__main__":
    main()
