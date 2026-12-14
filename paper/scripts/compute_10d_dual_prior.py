"""Compute corrected dual-prior (native = log-uniform k_p; reweighted w = k_p = uniform k_p),
fixed-sigma8 normalized linear matter power ratio log10[P_BT(k)/P_PL(k)], MAP & 2D HPD containment
diagnostics for 10D HERA-272 MCMC chains.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import cumulative_trapezoid
from products import CHAINS, OUTPUT, sha, write_json
from scipy.ndimage import gaussian_filter

ARCHIVE = CHAINS
OUT = OUTPUT / "qa/mf10d_physics_summary.json"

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
OMM, OMB, H_COSMO, TCMB = 0.308, 0.0484, 0.678, 2.728
K_GRID = np.geomspace(1.0, 30.0, 61)
K_REPORT = [3.0, 5.0, 10.0, 15.0, 20.0, 30.0]


def _eisenstein_hu_transfer(k_h: np.ndarray, *, h=H_COSMO, omm=OMM, omb=OMB, tcmb=TCMB) -> np.ndarray:
    """Production ps.c TFset_parameters/TFmdm, mode 6. Native k is in 1/Mpc."""
    k = np.asarray(k_h, dtype=float) * h
    m, b = omm * h**2, omb * h**2
    t = tcmb / 2.7
    zeq = 25000 * m / t**4  # 1 + z_eq
    keq = 0.0746 * m / t**2
    drag = 0.313 * m ** (-0.419) * (1 + 0.607 * m**0.674)
    zd = (1 + drag * b ** (0.238 * m**0.223)) * 1291 * m**0.251 / (1 + 0.659 * m**0.828)
    yd = zeq / (1 + zd)
    re = 31500 * b / t**4 / zeq
    rd = re * yd
    sound = (
        2 / (3 * keq) * np.sqrt(6 / re) * np.log((np.sqrt(1 + rd) + np.sqrt(rd + re)) / (1 + np.sqrt(re)))
    )
    nu = 1e-10  # OMn = 0, native floor, N_nu = 1
    nub = nu + omb / omm
    pc = (np.sqrt(1 + 24 * (1 - nub)) - 5) / 4
    pcb = (np.sqrt(1 + 24 * (1 - nu)) - 5) / 4
    a = (1 - nub) / (1 - nu) * (2 * (pc + pcb) + 5) / (4 * pcb + 5)
    a *= (1 - 0.553 * nub + 0.126 * nub**3) / (1 - 0.193 * np.sqrt(nu) + 0.169 * nu)
    a *= (1 + yd) ** (pc - pcb)
    a *= 1 + (pcb - pc) / 2 * (1 + 1 / (4 * pc + 3) / (4 * pcb + 7)) / (1 + yd)
    q = k * t**2 / m
    qe = q / (np.sqrt(a) + (1 - np.sqrt(a)) / (1 + (0.43 * k * sound) ** 4))
    l = np.log(np.e + 1.84 * np.sqrt(a) * qe / (1 - 0.949 * nub))
    tf = l / (l + qe**2 * (14.4 + 325 / (1 + 60.5 * qe**1.11)))
    qnu = 3.92 * q / np.sqrt(nu)
    return tf * (1 + 1.2 * nu**0.64 / (qnu ** (-1.6) + qnu**0.8))


class FixedSigma8Norm:
    """Mode-6 top-hat variance at R=8/h Mpc. Interpolate the *integral*, never the draws."""

    def __init__(self, n_kp=601, n_ms=101):
        self.lkp_grid = np.linspace(0.0, np.log10(30.0), n_kp)
        self.ms_grid = np.linspace(0.5, 4.0, n_ms)
        kp = 10**self.lkp_grid
        k = np.unique(np.r_[1e-99 / 8, np.geomspace(1e-8, 350 / 8, 65536), kp])
        x = k * 8
        w = np.ones_like(x)
        m = x >= 1e-4
        w[m] = 3 * (np.sin(x[m]) - x[m] * np.cos(x[m])) / x[m] ** 3
        base = k ** (2 + NS_PL) * (_eisenstein_hu_transfer(k) * w) ** 2
        # Pre-integrate both pieces at the exact tabulated pivot knots.
        idx = np.searchsorted(k, kp)
        lo = cumulative_trapezoid(base, k, initial=0.0)
        self.i_pl = float(lo[-1])
        table = np.empty((n_kp, n_ms))
        for j, slope in enumerate(self.ms_grid - NS_PL):
            hi = cumulative_trapezoid((base * k**slope)[::-1], -k[::-1], initial=0.0)[::-1]
            table[:, j] = np.log10(self.i_pl / (lo[idx] + hi[idx] / kp**slope))
        self._interp = RectBivariateSpline(self.lkp_grid, self.ms_grid, table)

    def log10_amp_ratio(self, kp, ms):
        kp, ms = np.broadcast_arrays(kp, ms)
        if not np.all((kp >= 1) & (kp <= 30) & (ms >= 0.5) & (ms <= 4)):
            raise ValueError("Spectrum outside the production grid")
        return np.where(ms == NS_PL, 0.0, self._interp.ev(np.log10(kp), ms))

    def pl_mpc3(self, k_h):
        """P(k) in Mpc^3, with the 2 pi^2 and h^-3 volume factors."""
        return (
            2
            * np.pi**2
            * 0.815**2
            / self.i_pl
            * (k_h**NS_PL * _eisenstein_hu_transfer(k_h) ** 2)
            / H_COSMO**3
        )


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
    lkp: np.ndarray,
    ms: np.ndarray,
    truth_kp: float,
    truth_ms: float,
    weights: np.ndarray,
    bins: int = 40,
    sigma: float = 1.15,
) -> float:
    """Return smoothed 2D HPD credible level (fraction of posterior mass with density >= truth cell)."""
    hist, xe, ye = np.histogram2d(
        lkp, ms, bins=bins, range=[[0.0, np.log10(30.0)], [0.5, 4.0]], weights=weights
    )
    dens = gaussian_filter(hist, sigma=sigma, mode="reflect")
    ix = int(np.clip(np.searchsorted(xe, np.log10(truth_kp)) - 1, 0, bins - 1))
    iy = int(np.clip(np.searchsorted(ye, truth_ms) - 1, 0, bins - 1))
    d_truth = float(dens[ix, iy])
    total = float(np.sum(dens))
    return float(np.sum(dens[dens >= d_truth]) / max(total, 1e-30))


def summarize_chain(path: Path, truth_kp: float, truth_ms: float) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required MCMC chain file missing: {path}")
    with np.load(path, allow_pickle=False) as d:
        burn_idx = int(d["burnin"]) // int(d["thin"])
        raw = d["chain"]
        truth = d["truth_th10"]
        lp = d["logp"][burn_idx:].reshape(-1) if "logp" in d else None
    if raw.ndim != 4 or raw.shape[1:] != (2, 64, 10) or not 0 <= burn_idx < len(raw):
        raise ValueError(f"Missing ordered ensembles or invalid burn-in in {path}")
    if not np.isfinite(raw).all() or not np.allclose(truth[8:], (truth_kp, truth_ms)):
        raise ValueError(f"Nonfinite samples or mismatched truth in {path}")
    s = raw[burn_idx:].reshape(-1, 10)
    if lp is None or len(lp) != len(s) or not np.isfinite(lp).all():
        raise ValueError(f"Missing or invalid log likelihood in {path}")
    kp = s[:, 8]
    lkp = np.log10(kp)
    ms = s[:, 9]
    alpha_star = s[:, 1]
    lx = s[:, 6]

    w_logu = np.ones_like(kp)
    w_unif = kp.copy()
    ess_unif = float((w_unif.sum() ** 2) / np.sum(w_unif**2))

    amp = NORM_CALC.log10_amp_ratio(kp, ms)
    truth_amp = float(NORM_CALC.log10_amp_ratio(truth_kp, truth_ms))
    # Sort once per scale for both priors. No random subsetting.
    bands = [[], []]
    for k in [*K_GRID, *K_REPORT]:
        value = amp + (ms - NS_PL) * np.log10(np.maximum(k / kp, 1))
        order = np.argsort(value)
        for curves, w in zip(bands, [w_logu, w_unif]):
            cdf = np.cumsum(w[order])
            curves.append(np.interp([0.025, 0.16, 0.50, 0.84, 0.975], cdf / cdf[-1], value[order]))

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
        bf = (p_gt_pl / (1.0 - p_gt_pl)) / (p_prior_gt / (1.0 - p_prior_gt)) if 0 < p_gt_pl < 1 else None

        corrs = {
            "log10_kp_vs_ms": round(weighted_corr(lkp, ms, weights), 4),
            "alpha_star_vs_log10_kp": round(weighted_corr(alpha_star, lkp, weights), 4),
            "alpha_star_vs_ms": round(weighted_corr(alpha_star, ms, weights), 4),
            "L_X_vs_log10_kp": round(weighted_corr(lx, lkp, weights), 4),
            "L_X_vs_ms": round(weighted_corr(lx, ms, weights), 4),
        }

        qs_all = np.asarray(bands[int(is_unif)])
        q025, q16, q50, q84, q975 = qs_all[: len(K_GRID)].T.tolist()
        pk_at_k = {}
        truth_rep = truth_amp + (truth_ms - NS_PL) * np.log10(
            np.maximum(np.asarray(K_REPORT) / truth_kp, 1.0)
        )
        for j, kval in enumerate(K_REPORT):
            qs = qs_all[len(K_GRID) + j]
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
            # Density in log10(kp), with physical t_STAR. Saved logp has no t_STAR Jacobian.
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
            "bf_blue_vs_nonblue": None if bf is None else round(bf, 4),
            "nonblue_draws": int(np.count_nonzero(ms <= NS_PL)),
            "sigma8_norm_shift_dex": {
                "truth": round(truth_amp, 10),
                "med_draw": round(float(weighted_quantiles(amp, weights, (0.5,))[0]), 10),
                "min_draw": round(float(np.min(amp)), 10),
                "max_abs_draw": round(float(np.max(np.abs(amp))), 10),
            },
            "map_point": map_diag,
            "truth_2d_hpd_containment": None if truth_ms == NS_PL else round(hpd_2d_truth, 4),
            "correlations": corrs,
            "params": out_params,
            "pk_at_k": pk_at_k,
            "pk_curve": {
                "k_h_Mpc": K_GRID.tolist(),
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
        "chain_sha256": sha(path),
        "normalization": "mode6_TFmdm_sigma8_0.815_R8_kR_max350",
        "status": "provisional",
        "log_uniform_kp_native": block(w_logu, float(len(kp)), False),
        "uniform_kp_reweighted": block(w_unif, ess_unif, True),
    }


SPECS = [
    ("pl_10d", "chain_mf10d_pl_v3_norm.npz", 10.0, NS_PL),
    ("bt10_10d", "chain_mf10d_bt10_v3_norm.npz", 10.0, 2.5),
    ("bt3_10d", "chain_mf10d_bt3_v3_norm.npz", 3.0, 2.0),
]


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chains", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    from compute_8pt_horizon_summary import BENCHMARKS, aggregate

    results, _ = aggregate(args.chains, [b for b in BENCHMARKS if b[0].endswith("_10d")])
    write_json(args.out, results)


if __name__ == "__main__":
    main()
