"""Compute corrected dual-prior (native = log-uniform k_p; reweighted w = k_p = uniform k_p),
parameter correlations, and reconstructed linear matter power ratio log10[P_BT(k)/P_PL(k)]
for 10D HERA-272 MCMC chains (PL_10D, BT10_10D, BT3_10D).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ARCHIVE = Path("/Users/amadeus/Documents/ChatGPT/论文/output/ps_models_and_chains_20261126/chains")
OUT = Path("/Users/amadeus/Documents/ChatGPT/论文/output/merged_ab_prd_manuscript/qa/mf10d_physics_summary.json")

PARAM_NAMES = [
    "F_STAR10",
    "ALPHA_STAR",
    "F_ESC10",
    "ALPHA_ESC",
    "M_TURN",
    "t_STAR",
    "L_X",
    "NU_X_THRESH",
    "KP_h_Mpc",
    "MS",
]

NS_PL = 0.968
K_GRID = np.geomspace(1.0, 30.0, 61)
K_REPORT = [3.0, 5.0, 10.0, 15.0, 20.0, 30.0]


def weighted_quantiles(x: np.ndarray, w: np.ndarray, probs: tuple[float, ...]) -> list[float]:
    order = np.argsort(x)
    xs = x[order]
    ws = w[order]
    cdf = np.cumsum(ws) / np.sum(ws)
    return [float(v) for v in np.interp(probs, cdf, xs)]


def weighted_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w_norm = w / np.sum(w)
    mx = float(np.sum(w_norm * x))
    my = float(np.sum(w_norm * y))
    dx = x - mx
    dy = y - my
    cov = float(np.sum(w_norm * dx * dy))
    vx = float(np.sum(w_norm * dx * dx))
    vy = float(np.sum(w_norm * dy * dy))
    return cov / max(np.sqrt(vx * vy), 1e-30)


def log10_pk_ratio(k: np.ndarray, kp: np.ndarray, ms: np.ndarray) -> np.ndarray:
    """Return log10[P_BT(k)/P_PL(k)] = (m_s - n_s) * log10(max(k/k_p, 1)) for shape (N, len(k))."""
    ratio = np.maximum(k[None, :] / kp[:, None], 1.0)
    return (ms[:, None] - NS_PL) * np.log10(ratio)


def summarize_chain(path: Path, truth_kp: float, truth_ms: float) -> dict:
    d = np.load(path)
    burn_idx = int(d["burnin"]) // int(d["thin"])
    s = d["chain"][burn_idx:].reshape(-1, 10)
    kp = s[:, 8]
    lkp = np.log10(kp)
    ms = s[:, 9]
    alpha_star = s[:, 1]
    lx = s[:, 6]

    # Native 10D MCMC samples col 8 in log10(k_p) without a k_p Jacobian => log-uniform k_p prior.
    # Importance reweighting by w = k_p transforms to a uniform k_p prior on [1, 30] h/Mpc.
    w_logu = np.ones_like(kp)
    w_unif = kp.copy()
    ess_unif = float((w_unif.sum() ** 2) / np.sum(w_unif ** 2))

    # Subsample uniformly for fast P(k) band reconstruction (exact to <0.002 dex at 40k draws)
    rng = np.random.default_rng(20261128)
    sub_idx = rng.choice(len(kp), size=min(40000, len(kp)), replace=False)

    def block(weights: np.ndarray, ess: float) -> dict:
        out_params = {}
        for idx, name in enumerate(PARAM_NAMES):
            qs = weighted_quantiles(s[:, idx], weights, (0.025, 0.16, 0.50, 0.84, 0.975))
            out_params[name] = {
                "q025": round(qs[0], 4),
                "q16": round(qs[1], 4),
                "q50": round(qs[2], 4),
                "q84": round(qs[3], 4),
                "q975": round(qs[4], 4),
                "width_95": round(qs[4] - qs[0], 4),
            }
        p_gt_pl = float(np.sum(weights[ms > NS_PL]) / np.sum(weights))
        p_gt_1p5 = float(np.sum(weights[ms > 1.5]) / np.sum(weights))
        p_prior_gt = (4.0 - NS_PL) / (4.0 - 0.5)
        bf_bt_vs_pl = (p_gt_pl / max(1.0 - p_gt_pl, 1e-12)) / (p_prior_gt / (1.0 - p_prior_gt))

        corrs = {
            "log10_kp_vs_ms": round(weighted_corr(lkp, ms, weights), 4),
            "alpha_star_vs_log10_kp": round(weighted_corr(alpha_star, lkp, weights), 4),
            "alpha_star_vs_ms": round(weighted_corr(alpha_star, ms, weights), 4),
            "L_X_vs_log10_kp": round(weighted_corr(lx, lkp, weights), 4),
            "L_X_vs_ms": round(weighted_corr(lx, ms, weights), 4),
        }

        pk_sub = log10_pk_ratio(K_GRID, kp[sub_idx], ms[sub_idx])
        w_sub = weights[sub_idx]
        q025, q16, q50, q84, q975 = [], [], [], [], []
        for j in range(len(K_GRID)):
            qs = weighted_quantiles(pk_sub[:, j], w_sub, (0.025, 0.16, 0.50, 0.84, 0.975))
            q025.append(round(qs[0], 4))
            q16.append(round(qs[1], 4))
            q50.append(round(qs[2], 4))
            q84.append(round(qs[3], 4))
            q975.append(round(qs[4], 4))

        pk_at_k = {}
        pk_rep = log10_pk_ratio(np.asarray(K_REPORT, dtype=float), kp[sub_idx], ms[sub_idx])
        truth_rep = (truth_ms - NS_PL) * np.log10(np.maximum(np.asarray(K_REPORT) / truth_kp, 1.0))
        for j, kval in enumerate(K_REPORT):
            qs = weighted_quantiles(pk_rep[:, j], w_sub, (0.025, 0.16, 0.50, 0.84, 0.975))
            pk_at_k[f"k_{int(kval)}"] = {
                "truth_log10_ratio": round(float(truth_rep[j]), 4),
                "q025": round(qs[0], 4),
                "q16": round(qs[1], 4),
                "q50": round(qs[2], 4),
                "q84": round(qs[3], 4),
                "q975": round(qs[4], 4),
            }

        return {
            "ess_weight_only": round(ess, 1),
            "p_ms_gt_0p968": round(p_gt_pl, 6),
            "p_ms_gt_1p5": round(p_gt_1p5, 6),
            "bf_bt_vs_pl": round(bf_bt_vs_pl, 3),
            "correlations": corrs,
            "params": out_params,
            "pk_at_k": pk_at_k,
            "pk_curve": {
                "k_h_Mpc": [round(float(x), 4) for x in K_GRID],
                "q025": q025,
                "q16": q16,
                "q50": q50,
                "q84": q84,
                "q975": q975,
            },
        }

    return {
        "truth": {"kp_h_Mpc": truth_kp, "ms": truth_ms},
        "n_postburn": int(len(kp)),
        "log_uniform_kp_native": block(w_logu, float(len(kp))),
        "uniform_kp_reweighted": block(w_unif, ess_unif),
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    specs = [
        ("pl_10d", "chain_mf10d_pl_v3.npz", 10.0, 0.968),
        ("bt10_10d", "chain_mf10d_bt10_v3.npz", 10.0, 2.5),
        ("bt3_10d", "chain_mf10d_bt3_v3.npz", 3.0, 2.0),
    ]
    res = {}
    for key, fname, tkp, tms in specs:
        p = ARCHIVE / fname
        if p.exists():
            res[key] = summarize_chain(p, tkp, tms)
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    for k, v in res.items():
        lu = v["log_uniform_kp_native"]
        un = v["uniform_kp_reweighted"]
        print(
            f"{k}: log-u kp={lu['params']['KP_h_Mpc']['q50']:.2f} "
            f"[{lu['params']['KP_h_Mpc']['q025']:.2f},{lu['params']['KP_h_Mpc']['q975']:.2f}], "
            f"ms={lu['params']['MS']['q50']:.2f} [{lu['params']['MS']['q025']:.2f},{lu['params']['MS']['q975']:.2f}], "
            f"P(>0.968)={lu['p_ms_gt_0p968']:.4f} | "
            f"unif(w=kp) kp={un['params']['KP_h_Mpc']['q50']:.2f} "
            f"[{un['params']['KP_h_Mpc']['q025']:.2f},{un['params']['KP_h_Mpc']['q975']:.2f}], "
            f"ms={un['params']['MS']['q50']:.2f} [{un['params']['MS']['q025']:.2f},{un['params']['MS']['q975']:.2f}], "
            f"P(>0.968)={un['p_ms_gt_0p968']:.4f} | corr={lu['correlations']}"
        )


if __name__ == "__main__":
    main()
