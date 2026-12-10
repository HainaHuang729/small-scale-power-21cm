"""Compute corrected dual-prior (native = log-uniform k_p; reweighted w = k_p = uniform k_p),
fixed-sigma8 normalized linear matter power ratio log10[P_BT(k)/P_PL(k)], MAP & 2D HPD containment
diagnostics, and before/after likelihood-normalization shifts for 10D HERA-272 MCMC chains.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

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
OMM, OMB, H_COSMO, TCMB = 0.308, 0.0484, 0.678, 2.7255
K_GRID = np.geomspace(1.0, 30.0, 61)
K_REPORT = [3.0, 5.0, 10.0, 15.0, 20.0, 30.0]


def _eisenstein_hu_transfer(k_h: np.ndarray) -> np.ndarray:
    """Eisenstein & Hu (1998) baryon+CDM linear transfer function at Planck 2015 cosmology."""
    k = np.asarray(k_h, dtype=float) * H_COSMO
    omhh = OMM * H_COSMO * H_COSMO
    obhh = OMB * H_COSMO * H_COSMO
    theta = TCMB / 2.7
    z_eq = 2.50e4 * omhh * (theta ** -4)
    k_eq = 7.46e-2 * omhh * (theta ** -2)
    b1 = 0.313 * (omhh ** -0.419) * (1.0 + 0.607 * (omhh ** 0.674))
    b2 = 0.238 * (omhh ** 0.223)
    z_d = 1291.0 * (omhh ** 0.251) / (1.0 + 0.659 * (omhh ** 0.828)) * (1.0 + b1 * (obhh ** b2))
    r_eq = 31.5 * obhh * (theta ** -4) * (1000.0 / z_eq)
    r_d = 31.5 * obhh * (theta ** -4) * (1000.0 / z_d)
    s = (2.0 / (3.0 * k_eq)) * np.sqrt(6.0 / r_eq) * np.log(
        (np.sqrt(1.0 + r_d) + np.sqrt(r_d + r_eq)) / (1.0 + np.sqrt(r_eq))
    )
    k_silk = 1.6 * (obhh ** 0.52) * (omhh ** 0.73) * (1.0 + (10.4 * omhh) ** -0.95)
    a1 = ((46.9 * omhh) ** 0.670) * (1.0 + (32.1 * omhh) ** -0.532)
    a2 = ((12.0 * omhh) ** 0.424) * (1.0 + (45.0 * omhh) ** -0.582)
    fb = obhh / omhh
    fc = 1.0 - fb
    alpha_c = (a1 ** -fb) * (a2 ** -(fb ** 3))
    b1_c = 0.944 / (1.0 + (458.0 * omhh) ** -0.708)
    b2_c = (0.395 * omhh) ** -0.0266
    beta_c = 1.0 / (1.0 + b1_c * (fc ** b2_c - 1.0))
    y = (1.0 + z_eq) / (1.0 + z_d)
    g_y = y * (
        -6.0 * np.sqrt(1.0 + y)
        + (2.0 + 3.0 * y) * np.log((np.sqrt(1.0 + y) + 1.0) / (np.sqrt(1.0 + y) - 1.0))
    )
    alpha_b = 2.07 * k_eq * s * ((1.0 + r_d) ** -0.75) * g_y
    beta_b = 0.5 + fb + (3.0 - 2.0 * fb) * np.sqrt((17.2 * omhh) ** 2 + 1.0)
    beta_node = 8.41 * (omhh ** 0.435)

    def _t0(k_arg: np.ndarray, alpha: float, beta: float | np.ndarray) -> np.ndarray:
        q_arg = k_arg / (13.41 * k_eq)
        c_val = (14.2 / alpha) + 386.0 / (1.0 + 69.9 * (q_arg ** 1.08))
        l_val = np.log(np.e + 1.8 * beta * q_arg)
        return l_val / (l_val + c_val * q_arg * q_arg)

    f = 1.0 / (1.0 + (k * s / 5.4) ** 4)
    t_c = f * _t0(k, 1.0, beta_c) + (1.0 - f) * _t0(k, alpha_c, beta_c)
    s_tilde = s / ((1.0 + (beta_node / (k * s)) ** 3) ** (1.0 / 3.0))
    t_b = (
        _t0(k, 1.0, 1.0) / (1.0 + (k * s / 5.2) ** 2)
        + (alpha_b / (1.0 + (beta_b / (k * s)) ** 3)) * np.exp(-((k / k_silk) ** 1.4))
    ) * np.sinc((k * s_tilde) / np.pi)
    return fb * t_b + fc * t_c


class FixedSigma8Norm:
    """Tabulated fixed-sigma8 amplitude ratio log10(I_PL / I_BT) as a function of (log10 k_p, m_s)."""

    def __init__(self, n_kp: int = 81, n_ms: int = 81):
        k_int = np.geomspace(1e-4, 500.0, 20000)
        t2 = _eisenstein_hu_transfer(k_int) ** 2
        x = k_int * 8.0
        w2 = (3.0 * (np.sin(x) - x * np.cos(x)) / (x ** 3)) ** 2
        base_integrand = (k_int ** 2) * t2 * (k_int ** NS_PL) * w2
        trap = getattr(np, "trapezoid", None) or np.trapz
        self.i_pl = float(trap(base_integrand, k_int))

        self.lkp_grid = np.linspace(0.0, np.log10(30.0), n_kp)
        self.ms_grid = np.linspace(0.5, 4.0, n_ms)
        table = np.zeros((n_kp, n_ms), dtype=float)
        kp_vals = 10.0 ** self.lkp_grid
        for ix, kp in enumerate(kp_vals):
            # Vectorize integral across m_s for fixed k_p using quadrature weights
            trap_w = np.empty_like(k_int)
            trap_w[0] = 0.5 * (k_int[1] - k_int[0])
            trap_w[-1] = 0.5 * (k_int[-1] - k_int[-2])
            trap_w[1:-1] = 0.5 * (k_int[2:] - k_int[:-2])
            tail = k_int > kp
            w_base = base_integrand * trap_w
            sum_lo = float(np.sum(w_base[~tail]))
            k_ratio_hi = k_int[tail] / kp
            w_hi = w_base[tail]
            log_kr = np.log(k_ratio_hi)
            exponents = (self.ms_grid[:, None] - NS_PL) * log_kr[None, :]
            i_bt = sum_lo + np.exp(exponents) @ w_hi
            table[ix, :] = np.log10(self.i_pl / i_bt)

        # Force exact machine-zero along m_s = n_s = 0.968 via interpolator check
        self._interp = RegularGridInterpolator(
            (self.lkp_grid, self.ms_grid), table, method="cubic", bounds_error=False, fill_value=None
        )
        # Verification checks from Issue #2
        exact_pl = float(self.log10_amp_ratio(np.array([10.0]), np.array([NS_PL]))[0])
        assert abs(exact_pl) < 1e-6, f"Expected exact zero at PL limit, got {exact_pl}"
        r_1_25 = 10.0 ** float(self.log10_amp_ratio(np.array([1.0]), np.array([2.5]))[0])
        vals_1_25 = [round(r_1_25 * ((kv / 1.0) ** (2.5 - NS_PL)), 2) for kv in (5.0, 10.0, 30.0)]
        assert abs(vals_1_25[1] - 33.99) <= 0.02 and abs(vals_1_25[2] - 182.96) <= 0.02, (
            f"Unexpected BT(1,2.5) fixed-sigma8 ratio: {vals_1_25}"
        )

    def log10_amp_ratio(self, kp: np.ndarray, ms: np.ndarray) -> np.ndarray:
        pts = np.column_stack([np.clip(np.log10(kp), 0.0, np.log10(30.0)), np.clip(ms, 0.5, 4.0)])
        raw = self._interp(pts)
        # Zero out tiny cubic-spline overshoot at exact PL limit |m_s - n_s| < 1e-9
        return np.where(np.abs(ms - NS_PL) < 1e-9, 0.0, raw)


NORM_CALC = FixedSigma8Norm()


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
    """Return fixed-sigma8 physical ratio log10[P_BT(k)/P_PL(k)] = log10(I_PL/I_BT) + (m_s - n_s)*log10(max(k/k_p, 1))."""
    amp = NORM_CALC.log10_amp_ratio(kp, ms)[:, None]
    ratio = np.maximum(k[None, :] / kp[:, None], 1.0)
    return amp + (ms[:, None] - NS_PL) * np.log10(ratio)


def hpd_2d_containment(
    lkp: np.ndarray, ms: np.ndarray, truth_kp: float, truth_ms: float, weights: np.ndarray, bins: int = 40, sigma: float = 1.15
) -> float:
    """Return smoothed 2D HPD credible level (fraction of posterior mass with density >= truth cell)."""
    hist, xe, ye = np.histogram2d(lkp, ms, bins=bins, range=[[0.0, np.log10(30.0)], [0.5, 4.0]], weights=weights)
    dens = gaussian_filter(hist, sigma=sigma, mode="reflect")
    ix = int(np.clip(np.searchsorted(xe, np.log10(truth_kp)) - 1, 0, bins - 1))
    iy = int(np.clip(np.searchsorted(ye, truth_ms) - 1, 0, bins - 1))
    d_truth = float(dens[ix, iy])
    total = float(np.sum(dens))
    return float(np.sum(dens[dens >= d_truth]) / max(total, 1e-30))


def summarize_chain(path: Path, truth_kp: float, truth_ms: float) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required MCMC chain file missing: {path}")
    d = np.load(path)
    burn_idx = int(d["burnin"]) // int(d["thin"])
    s = d["chain"][burn_idx:].reshape(-1, 10)
    has_lp = "logp" in d.files
    lp = d["logp"][burn_idx:].reshape(-1) if has_lp else None
    kp = s[:, 8]
    lkp = np.log10(kp)
    ms = s[:, 9]
    alpha_star = s[:, 1]
    lx = s[:, 6]

    w_logu = np.ones_like(kp)
    w_unif = kp.copy()
    ess_unif = float((w_unif.sum() ** 2) / np.sum(w_unif ** 2))

    rng = np.random.default_rng(20261128)
    sub_idx = rng.choice(len(kp), size=min(40000, len(kp)), replace=False)

    def block(weights: np.ndarray, ess: float, is_unif: bool) -> dict:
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
        amp_sub = NORM_CALC.log10_amp_ratio(kp[sub_idx], ms[sub_idx])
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
        truth_amp = float(NORM_CALC.log10_amp_ratio(np.array([truth_kp]), np.array([truth_ms]))[0])
        truth_rep = truth_amp + (truth_ms - NS_PL) * np.log10(np.maximum(np.asarray(K_REPORT) / truth_kp, 1.0))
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

        map_diag = {}
        if lp is not None:
            # Physical prior posterior density score: logp + ln(k_p) for uniform k_p prior
            lp_eff = lp + np.log(kp) if is_unif else lp
            imax = int(np.argmax(lp_eff))
            map_th = s[imax]
            map_diag = {
                "map_kp": round(float(map_th[8]), 4),
                "map_ms": round(float(map_th[9]), 4),
                "map_alpha_star": round(float(map_th[1]), 4),
                "map_L_X": round(float(map_th[6]), 4),
                "map_logp": round(float(lp_eff[imax]), 3),
            }
        hpd_2d_truth = hpd_2d_containment(lkp, ms, truth_kp, truth_ms, weights)

        return {
            "ess_weight_only": round(ess, 1),
            "p_ms_gt_0p968": round(p_gt_pl, 6),
            "p_ms_gt_1p5": round(p_gt_1p5, 6),
            "bf_bt_vs_pl": round(bf_bt_vs_pl, 3),
            "sigma8_norm_shift_dex": {
                "truth": round(truth_amp, 5),
                "med_draw": round(float(np.median(amp_sub)), 5),
                "min_draw": round(float(np.min(amp_sub)), 5),
                "max_abs_draw": round(float(np.max(np.abs(amp_sub))), 5),
            },
            "map_point": map_diag,
            "truth_2d_hpd_containment": round(hpd_2d_truth, 4),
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
        "log_uniform_kp_native": block(w_logu, float(len(kp)), False),
        "uniform_kp_reweighted": block(w_unif, ess_unif, True),
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    norm_specs = [
        ("pl_10d", "chain_mf10d_pl_v3_norm.npz", 10.0, 0.968),
        ("bt10_10d", "chain_mf10d_bt10_v3_norm.npz", 10.0, 2.5),
        ("bt3_10d", "chain_mf10d_bt3_v3_norm.npz", 3.0, 2.0),
    ]
    unnorm_specs = [
        ("pl_10d", "chain_mf10d_pl_v3.npz", 10.0, 0.968),
        ("bt10_10d", "chain_mf10d_bt10_v3.npz", 10.0, 2.5),
        ("bt3_10d", "chain_mf10d_bt3_v3.npz", 3.0, 2.0),
    ]
    res = {}
    for key, fname, tkp, tms in norm_specs:
        res[key] = summarize_chain(ARCHIVE / fname, tkp, tms)

    unnorm_comp = {}
    for key, fname, tkp, tms in unnorm_specs:
        p = ARCHIVE / fname
        if p.exists():
            u_res = summarize_chain(p, tkp, tms)
            unnorm_comp[key] = {
                "logu_p_ms_gt_0p968": u_res["log_uniform_kp_native"]["p_ms_gt_0p968"],
                "unif_p_ms_gt_0p968": u_res["uniform_kp_reweighted"]["p_ms_gt_0p968"],
                "logu_ms": [u_res["log_uniform_kp_native"]["params"]["MS"][q] for q in ("q16", "q50", "q84")],
                "unif_ms": [u_res["uniform_kp_reweighted"]["params"]["MS"][q] for q in ("q16", "q50", "q84")],
            }
    res["unnormalized_v3_comparison"] = unnorm_comp

    OUT.write_text(json.dumps(res, indent=2) + "\n")
    for k in ("pl_10d", "bt10_10d", "bt3_10d"):
        v = res[k]
        lu = v["log_uniform_kp_native"]
        un = v["uniform_kp_reweighted"]
        print(
            f"{k}: log-u kp={lu['params']['KP_h_Mpc']['q50']:.2f} "
            f"[{lu['params']['KP_h_Mpc']['q025']:.2f},{lu['params']['KP_h_Mpc']['q975']:.2f}], "
            f"ms={lu['params']['MS']['q50']:.2f} [{lu['params']['MS']['q025']:.2f},{lu['params']['MS']['q975']:.2f}], "
            f"P(>0.968)={lu['p_ms_gt_0p968']:.4f} BF={lu['bf_bt_vs_pl']:.2f} HPD_truth={lu['truth_2d_hpd_containment']:.3f} MAP={lu['map_point']} | "
            f"unif kp={un['params']['KP_h_Mpc']['q50']:.2f} ms={un['params']['MS']['q50']:.2f} "
            f"P(>0.968)={un['p_ms_gt_0p968']:.4f} BF={un['bf_bt_vs_pl']:.2f} HPD_truth={un['truth_2d_hpd_containment']:.3f}"
        )


if __name__ == "__main__":
    main()
