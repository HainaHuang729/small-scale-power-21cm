"""Pointwise power bands for the archived runs and the independent matched pilot."""
import json

import numpy as np
from scipy.special import spherical_jn
from scipy.stats import qmc

from compute_10d_dual_prior import (
    H_COSMO,
    K_GRID,
    NORM_CALC,
    NS_PL,
    PARAM_NAMES,
    _eisenstein_hu_transfer,
    log10_pk_ratio,
    weighted_quantiles,
)
from products import INPUTS, OUTPUT, QA, sha, write_json

TAGS = ("pl", "bt10", "bt3")
PRIORS = ("log_uniform_kp_native", "uniform_kp_reweighted")
PROBS = (0.025, 0.16, 0.50, 0.84, 0.975)
K_NYQUIST = np.pi * 512 / 250  # 1/Mpc, geometric only
STEM = "fig_power_spectrum_constraints_common"


def planck18(k_phys):
    """Illustrative mode-6 transfer with rounded Planck 2018 VI parameters."""
    h = 0.674

    def shape(k):
        return k**0.965 * _eisenstein_hu_transfer(k, h=h, omm=0.315, omb=0.0224 / h**2, tcmb=2.7255) ** 2

    grid = np.geomspace(1e-8, 350 / 8, 65536)
    integ = np.trapezoid(grid**2 * shape(grid) * (3 * spherical_jn(1, 8 * grid) / (8 * grid)) ** 2, grid)
    return 2 * np.pi**2 * 0.811**2 * shape(k_phys / h) / (h**3 * integ)


def projection(draws, linear):
    if draws.ndim != 2 or draws.shape[1] != 10 or not len(draws) or not np.isfinite(draws).all():
        raise ValueError("Expected nonempty 10D draws")
    k, m = draws[:, 8:].T
    weights = k if linear else np.ones_like(k)
    ratio = log10_pk_ratio(K_GRID, k, m)
    bands = np.array([weighted_quantiles(v, weights, PROBS) for v in ratio.T]).T
    p = float(weights[m > NS_PL].sum() / weights.sum())
    odds0 = (4 - NS_PL) / (NS_PL - 0.5)
    return bands, dict(
        p_blue=p,
        nonblue=int((m <= NS_PL).sum()),
        bf_blue_vs_nonblue=p / ((1 - p) * odds0) if 0 < p < 1 else None,
        weight_only_ess=float(weights.sum() ** 2 / (weights @ weights)),
    )


def assemble():
    summary = QA / "prd_horizon_8pt_10d_summary.json"
    history = json.loads(summary.read_text())
    if len(history) != 8:
        raise ValueError("Expected eight historical mocks")
    hashes = json.loads((INPUTS / "chains.json").read_text())["sha256"]
    k = K_GRID * H_COSMO
    pl = NORM_CALC.pl_mpc3(K_GRID)
    data = dict(
        k_Mpc_inv=k,
        k_h_Mpc=K_GRID,
        P_PL_Mpc3=pl,
        P_Planck18_approx_Mpc3=planck18(k),
        above_IC_Nyquist=k > K_NYQUIST,
        quantiles=PROBS,
    )
    report = dict(
        status="Provisional. No calibrated scale interval or independent band amplitudes.",
        parameters=PARAM_NAMES,
        priors=PRIORS,
        quantiles=PROBS,
        h=H_COSMO,
        transfer="mode 6, fixed sigma8=0.815, z=0",
        ic_nyquist_Mpc_inv=K_NYQUIST,
        planck18_reference="https://arxiv.org/abs/1807.06209 (rounded, same transfer approximation)",
        posterior="SMC with 512 particles per run. Repeat on identical mocks. No native validation.",
        data="LF34, plus observed split-normal tau, plus dark-pixel bound (D0), plus Asimov PS (D1)",
        rule="chi2_LF<=51, abs(tau pull)<=2, xHI(5.9)<=0.16. Select two distinct passing draws at random.",
        summary_sha256=sha(summary),
        pilot_sha256={},
        selected={},
        historical={},
        repeats=[],
    )

    def save(key, bands):
        if bands.shape != (5, len(k)) or not np.isfinite(bands).all() or (np.diff(bands, axis=0) < 0).any():
            raise ValueError(f"Invalid quantiles for {key}")
        data[key + "_log10_ratio"] = bands
        data[key + "_P_Mpc3"] = pl * 10**bands
        data[key + "_width95_dex"] = bands[-1] - bands[0]

    prior = np.zeros((2**14, 10))
    u = qmc.Sobol(2, seed=20261212).random_base2(14)
    prior[:, 8], prior[:, 9] = 30 ** u[:, 0], 0.5 + 3.5 * u[:, 1]
    for i, name in enumerate(PRIORS):
        save(f"p{i}_prior", projection(prior, i)[0])
        for key, row in history.items():
            if row["chain_sha256"] not in hashes.values() or row["n_postburn"] != 460800:
                raise ValueError("Wrong historical chain")
            report["historical"][key] = row["convergence"]
            curve = row[name]["pk_curve"]
            if not np.allclose(curve["k_h_Mpc"], K_GRID):
                raise ValueError("Incompatible grid")
            save(
                f"p{i}_historic_{key}", np.array([curve[f] for f in ("q025", "q16", "q50", "q84", "q975")])
            )
    fixed = {}
    for r, filename in enumerate(("pilot.npz", "pilot_repeat.npz")):
        path = INPUTS / filename
        report["pilot_sha256"][filename] = sha(path)
        with np.load(path) as f:
            a = dict(f)
        run = dict(seed=int(a["seed"]), priors={})
        keys = ["LF", "LF_tau", "D0"]
        for tag in TAGS:
            choices = a[tag + "_selected"]
            if len(set(choices)) != 2 or not np.all(a[tag + "_pass"][choices]):
                raise ValueError("Invalid candidate selection")
            entries = []
            for j, idx in enumerate(choices):
                key = f"D1_{tag}_{j}"
                keys.append(key)
                row = a[tag][idx]
                lf, tau, xhi, tau_ll, xhi_ll = a[tag + "_diagnostics"][idx].tolist()
                entries.append(
                    dict(
                        key=key,
                        index=int(idx),
                        theta=row.tolist(),
                        chi2_lf=-2 * lf,
                        tau=tau,
                        xhi59=xhi,
                        tau_chi2=-2 * tau_ll,
                        xhi_chi2=-2 * xhi_ll,
                    )
                )
                if not r:
                    fixed[key] = a[key + "_mock"]
                elif not np.array_equal(fixed[key], a[key + "_mock"]):
                    raise ValueError("Repeat changes truth")
            report["selected"][tag] = dict(
                n_pass=int(a[tag + "_pass"].sum()), n=len(a[tag]), injections=entries
            )
        for i, name in enumerate(PRIORS):
            stats = run["priors"][name] = {}
            for key in keys:
                if len(a[key]) != 512:
                    raise ValueError("Missing pilot particles")
                bands, stats[key] = projection(a[key], i)
                prefix = f"p{i}_r{r}_"
                save(prefix + key, bands)
                if key.startswith("D1"):
                    data[prefix + key + "_delta_width95_dex"] = (bands[-1] - bands[0]) - data[
                        prefix + "D0_width95_dex"
                    ]
        report["repeats"].append(run)
    if report["repeats"][0]["seed"] == report["repeats"][1]["seed"]:
        raise ValueError("Duplicate repeat seed")
    return data, report


def draw(d):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from style_prd import (
        apply_prd_style,
        export_prd_figure,
        NAVY,
        SLATE,
        AMBER,
        INK,
        DOUBLE_COL_MM,
        MM_TO_IN,
    )

    apply_prd_style()
    fig, axes = plt.subplots(
        4, 3, figsize=(DOUBLE_COL_MM * MM_TO_IN, 213 * MM_TO_IN), sharex=True, sharey="row"
    )
    fig.subplots_adjust(left=0.11, right=0.983, top=0.864, bottom=0.088, wspace=0.13, hspace=0.49)
    k = d["k_Mpc_inv"]
    colors = (NAVY, "#137663", AMBER)
    for row in range(4):
        for col, tag in enumerate(TAGS):
            ax = axes[row, col]
            color = colors[col] if row != 1 else NAVY
            label = ("PL", "BT10", "BT3")[col]
            ax.axvspan(K_NYQUIST, k[-1], facecolor="#f9ede3", lw=0, zorder=0)
            ax.set(xscale="log", xlim=(k[0], k[-1]))
            if row == 0:
                title = f"Conditional mock   {label}"
                b = d["p0_historic_" + tag + "_10d_P_Mpc3"]
                ax.set(yscale="log", ylim=(0.025, 380))
                ax.tick_params(axis="y", labelsize=10)
                ax.plot(k, d["P_PL_Mpc3"], color=INK, ls="--", lw=1, zorder=4)
                ax.plot(k, d["P_Planck18_approx_Mpc3"], color=AMBER, ls=":", lw=1.25, zorder=5)
            else:
                if row == 1:
                    name = ("LF", "LF_tau", "D0")[col]
                    title = ("UV LF", r"UV LF + $\tau$", r"UV LF + $\tau$ + $x_{\rm HI}$")[col]
                    guide = "p0_prior"
                else:
                    name = f"D1_{tag}_{row-2}"
                    title = f"{label}   injection {row-1}"
                    guide = "p0_r0_D0"
                b = d["p0_r0_" + name + "_log10_ratio"]
                base = d[guide + "_log10_ratio"]
                ax.fill_between(k, base[1], base[3], lw=0, color="#999da3", alpha=0.26)
                ax.plot(k, d["p0_r1_" + name + "_log10_ratio"][2], color=color, ls="--", lw=1.1, zorder=5)
                ax.plot(k, d["p1_r0_" + name + "_log10_ratio"][2], color=INK, ls=":", lw=1.1, zorder=5)
                ax.axhline(0, color=SLATE, lw=0.6)
                ax.set(ylim=(-0.55, 2.65), yticks=[0, 1, 2])
            ax.fill_between(k, b[0], b[4], color=color, alpha=0.12, lw=0)
            ax.fill_between(k, b[1], b[3], color=color, alpha=0.26, lw=0)
            ax.plot(k, b[2], color=color, lw=1.45)
            ax.set_title(title, fontsize=10, loc="left", pad=4)
            ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
            if not col:
                ax.set_ylabel(r"$P_m(k,0)$ (Mpc$^3$)" if row == 0 else r"$\log_{10}(P_m/P_{\rm PL})$")
    fig.text(0.11, 0.971, "Linear matter power at z = 0", fontsize=12, weight="bold")
    fig.text(0.98, 0.971, "Provisional projections", fontsize=10, ha="right", color=SLATE)
    handles = [
        Line2D([], [], color=NAVY, label="Median, 68% and 95% bands"),
        Line2D([], [], color=INK, ls="--", label="PL (top) or repeat"),
        Line2D([], [], color=AMBER, ls=":", label="Planck 2018 approx. (top)"),
        Line2D([], [], color=INK, ls=":", label="Uniform break prior (ratios)"),
        Patch(facecolor="#dddfe1", label="Prior (row 2) or D0, 68%"),
        Patch(facecolor="#f9ede3", label="Above IC Nyquist"),
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        fontsize=8.4,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.958),
        handlelength=1.65,
        columnspacing=1.15,
        handletextpad=0.4,
    )
    fig.text(0.55, 0.036, r"Comoving matter wavenumber $k$ (Mpc$^{-1}$)", ha="center", fontsize=10)
    return export_prd_figure(
        fig, OUTPUT / "figures", STEM, alignment_kwargs={"axes": axes.ravel().tolist()}
    )


def main():
    data, report = assemble()
    qa = OUTPUT / "qa"
    qa.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(qa / "power_bands.npz", **data)
    report["power_bands_sha256"] = sha(qa / "power_bands.npz")
    write_json(qa / "conditioned_pilot.json", report)
    print(draw(data))


if __name__ == "__main__":
    main()
