"""Compute unified 8-point normalized 10D posterior summary (red-tilt through deep blind spot)."""
from __future__ import annotations

import json
from pathlib import Path

from compute_10d_dual_prior import ARCHIVE, NS_PL, summarize_chain

MANUSCRIPT_DIR = Path("/Users/amadeus/Documents/ChatGPT/论文/output/merged_ab_prd_manuscript")
QA_DIR = MANUSCRIPT_DIR / "qa"
OUT_PATH = QA_DIR / "prd_horizon_8pt_10d_summary.json"

BENCHMARKS = [
    ("rt_5_0p5",  "RT (5, 0.5)",   "chain_horizon_rt_5_0p5_v3_norm.npz",  5.0,  0.50,  "report_horizon_rt_5_0p5_v3_norm.json"),
    ("bt3_10d",   "BT (3, 2.0)",   "chain_mf10d_bt3_v3_norm.npz",         3.0,  2.00,  "prd_review_v3_norm_report.json"),
    ("pl_10d",    "PL (10, 0.968)","chain_mf10d_pl_v3_norm.npz",          10.0, 0.968, "prd_review_v3_norm_report.json"),
    ("bt_10_1p8", "BT (10, 1.8)",  "chain_horizon_bt_10_1p8_v3_norm.npz", 10.0, 1.80,  "report_horizon_bt_10_1p8_v3_norm.json"),
    ("bt10_10d",  "BT (10, 2.5)",  "chain_mf10d_bt10_v3_norm.npz",        10.0, 2.50,  "prd_review_v3_norm_report.json"),
    ("bt_15_2p5", "BT (15, 2.5)",  "chain_horizon_bt_15_2p5_v3_norm.npz", 15.0, 2.50,  "report_horizon_bt_15_2p5_v3_norm.json"),
    ("bt_20_2p5", "BT (20, 2.5)",  "chain_horizon_bt_20_2p5_v3_norm.npz", 20.0, 2.50,  "report_horizon_bt_20_2p5_v3_norm.json"),
    ("bt_20_3p0", "BT (20, 3.0)",  "chain_horizon_bt_20_3p0_v3_norm.npz", 20.0, 3.00,  "report_horizon_bt_20_3p0_v3_norm.json"),
]


def _augment_rt_odds(block: dict) -> None:
    p_gt = float(block["p_ms_gt_0p968"])
    p_lt = 1.0 - p_gt
    prior_lt = (NS_PL - 0.5) / (4.0 - 0.5)
    prior_gt = 1.0 - prior_lt
    block["p_ms_lt_0p968"] = round(p_lt, 6)
    block["bf_rt_vs_pl"] = round((p_lt / max(p_gt, 1e-12)) / (prior_lt / prior_gt), 3)


def main() -> None:
    v3_rep = json.loads((QA_DIR / "prd_review_v3_norm_report.json").read_text())
    chpc_rep = json.loads((QA_DIR / "chpc_supp_20261209_v4_report.json").read_text())
    deep_d = chpc_rep.get("suite_d_horizon_and_variance", {}).get("deep_horizon", {})

    out: dict[str, dict] = {}
    for key, label, fname, kp, ms, rep_file in BENCHMARKS:
        res = summarize_chain(ARCHIVE / fname, kp, ms)
        res["label"] = label
        _augment_rt_odds(res["log_uniform_kp_native"])
        _augment_rt_odds(res["uniform_kp_reweighted"])

        if rep_file == "prd_review_v3_norm_report.json":
            sub_k = key.replace("_10d", "")
            r = v3_rep[sub_k]
            res["convergence"] = {
                "max_Rhat": r["max_Rhat"],
                "min_len_over_ensemble_iat": r["min_len_over_ensemble_iat"],
                "min_len_over_walker_iat": r["min_len_over_walker_iat"],
            }
            if sub_k == "pl":
                res["snr_vs_pl_272"] = 0.0
            elif sub_k == "bt10":
                res["snr_vs_pl_272"] = 30.3
            elif sub_k == "bt3":
                res["snr_vs_pl_272"] = 30.9
        else:
            r = json.loads((QA_DIR / rep_file).read_text())
            res["convergence"] = {
                "max_Rhat": r["max_Rhat"],
                "min_len_over_ensemble_iat": r["min_len_over_ensemble_iat"],
                "min_len_over_walker_iat": r["min_len_over_walker_iat"],
            }
            res["snr_vs_pl_272"] = r["snr_vs_pl_272"]
            res["tau_ref"] = r["tau_ref"]
            if key in deep_d:
                res["snr_z10_slice"] = deep_d[key]["snr_vs_pl"]["snr_z10"]
        out[key] = res

    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_PATH}")
    print(f"{'Model':<14} {'maxRhat':>7} {'minIAT':>7} {'SNR272':>7} {'P(>PL) lu/un':>15} {'BF_bt':>8} {'BF_rt':>7} {'pk20_med (truth)':>22}")
    for key, label, *_ in BENCHMARKS:
        d = out[key]
        lu = d["log_uniform_kp_native"]
        un = d["uniform_kp_reweighted"]
        pk20 = lu["pk_at_k"]["k_20"]
        p_str = f"{lu['p_ms_gt_0p968']*100:5.1f}%/{un['p_ms_gt_0p968']*100:5.1f}%"
        bf_str = ">150" if lu["bf_bt_vs_pl"] > 150 else f"{lu['bf_bt_vs_pl']:.2f}"
        pk_str = f"{pk20['q50']:+.3f} ({pk20['truth_log10_ratio']:+.3f})"
        print(
            f"{label:<14} {d['convergence']['max_Rhat']:7.4f} {d['convergence']['min_len_over_ensemble_iat']:7.1f} "
            f"{d['snr_vs_pl_272']:7.2f} {p_str:>15} {bf_str:>8} {lu['bf_rt_vs_pl']:7.3f} {pk_str:>22}"
        )


if __name__ == "__main__":
    main()
