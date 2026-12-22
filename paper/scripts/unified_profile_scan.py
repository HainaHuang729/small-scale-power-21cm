"""Unified-likelihood, finer-grid profile-likelihood sensitivity scan on GPU.

Uses the exact main-chain Likelihood (real 34-pt HST+JWST UV LF, Planck 2018
asymmetric tau_e, McGreer+15 xHI(5.9), and normalized variable-variance HERA-272
likelihood with PL-invariant surrogate pl_width=WIDTH) on a 16x12 (kp, ms) grid.

Computes five tiers for direct consistency and multi-history comparison:
  1. lf                   : 34-pt HST+JWST UV LF (4 astro params)
  2. d0                   : Exact observed D0 = UV LF + Planck 2018 tau_e + McGreer+15 (6 astro params)
  3. d0_hera_pl1_norm     : Exact D0 + PL 1 (D1_pl_0) mock HERA-272, normalized variable variance (8 params)
  4. d0_hera_pl2_norm     : Exact D0 + PL 2 (D1_pl_1) mock HERA-272, normalized variable variance (8 params)
  5. d0_hera_pl1_fixedcov : Exact D0 + PL 1 (D1_pl_0) mock HERA-272, fixed PL 1 variance quadratic-only (8 params)
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
import torch

from forecast import Likelihood, gaussian_terms
from products import INPUTS, QA, sha, write_json

KP_VALS = [1.0, 1.35, 1.8, 2.4, 3.0, 3.7, 4.5, 5.5, 6.7, 8.2, 10.0, 12.0, 14.5, 18.0, 23.0, 30.0]
MS_VALS = [0.5, 0.968, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0]
NAMES = ["F_STAR10", "ALPHA_STAR", "F_ESC10", "ALPHA_ESC", "M_TURN", "t_STAR", "L_X", "NU_X_THRESH"]


def make_evaluator(like, tier, mock_ps=None, fixed_var_ref=None):
    """Return vectorized log-likelihood evaluator f(theta_10d) -> (N,)."""
    r = like.ref
    sigma = r["sigma_obs"]
    floor = like.model.oof_bin_floor
    if tier == "lf":
        def eval_fn(x):
            return like.jwst.loglike_batch(x)
        return eval_fn, [0, 1, 4, 5]

    if tier == "d0":
        def eval_fn(x):
            return like.components(x)["total"]
        return eval_fn, [0, 1, 2, 3, 4, 5]

    if fixed_var_ref is None:
        # Exact main-chain normalized variable-variance likelihood
        def eval_fn(x):
            return like.components(x, mock=mock_ps)["total"]
        return eval_fn, [0, 1, 2, 3, 4, 5, 6, 7]

    # Fixed-PL-variance quadratic-only 21-cm term + exact D0
    def eval_fn(x):
        c = like.components(x)
        ps, _ = like.model.predict_ps_and_sig(x)
        quad, _ = gaussian_terms(ps, mock_ps, sigma, floor, variance_reference=fixed_var_ref)
        return c["total"] + quad
    return eval_fn, [0, 1, 2, 3, 4, 5, 6, 7]


def optimize_grid(like, tier, base_astro, anchor_astros, mock_ps=None, fixed_var_ref=None, seed=20261222):
    """Vectorized GPU DE + neighbor propagation + SciPy Powell polish across all 16x12 cells."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    eval_fn, active = make_evaluator(like, tier, mock_ps=mock_ps, fixed_var_ref=fixed_var_ref)
    active = np.asarray(active, dtype=int)
    d_act = len(active)
    lo = like.ref["lo"][:8].copy()
    hi = like.ref["hi"][:8].copy()
    lo_a, hi_a = lo[active], hi[active]
    span_a = hi_a - lo_a

    # Build unique cell list: PL row (ms=0.968) is strictly kp-invariant -> solve once at kp=10.0, verify all 16
    pl_ms_idx = MS_VALS.index(0.968)
    cells = []
    for im, ms in enumerate(MS_VALS):
        if im == pl_ms_idx:
            cells.append((10.0, ms, -1, im))
        else:
            for ik, kp in enumerate(KP_VALS):
                cells.append((kp, ms, ik, im))
    nc = len(cells)
    kp_c = np.array([c[0] for c in cells])
    ms_c = np.array([c[1] for c in cells])

    def build_10d(u_act, cell_idx=None):
        """u_act shape (..., d_act) in [0,1]. cell_idx None -> shape (nc, P, d_act)."""
        if cell_idx is None:
            C, P, _ = u_act.shape
            x = np.broadcast_to(base_astro, (C, P, 8)).copy()
            x[:, :, active] = lo_a + u_act * span_a
            kp_arr = np.broadcast_to(kp_c[:, None, None], (C, P, 1))
            ms_arr = np.broadcast_to(ms_c[:, None, None], (C, P, 1))
            return np.concatenate([x, kp_arr, ms_arr], axis=-1).reshape(-1, 10)
        x = np.broadcast_to(base_astro, (len(u_act), 8)).copy()
        x[:, active] = lo_a + u_act * span_a
        kp_arr = np.full((len(u_act), 1), kp_c[cell_idx])
        ms_arr = np.full((len(u_act), 1), ms_c[cell_idx])
        return np.concatenate([x, kp_arr, ms_arr], axis=-1)

    def eval_pop(u_pop):
        # Evaluate in chunks of 4096 to keep GPU memory low and fast
        x = build_10d(u_pop)
        out = np.empty(len(x), dtype=float)
        bs = 4096
        for i in range(0, len(x), bs):
            out[i : i + bs] = eval_fn(x[i : i + bs])
        return out.reshape(u_pop.shape[0], u_pop.shape[1])

    # Population size P=40 per cell (7,080 parallel walkers total)
    P = 40
    u = rng.uniform(0.0, 1.0, (nc, P, d_act))
    # Seed with known good anchors + perturbed copies
    u_anchors = [np.clip((a[active] - lo_a) / span_a, 0.0, 1.0) for a in anchor_astros]
    for k, ua in enumerate(u_anchors):
        if k < P:
            u[:, k, :] = ua
    for k in range(len(u_anchors), min(len(u_anchors) + 12, P)):
        ua = u_anchors[k % len(u_anchors)]
        u[:, k, :] = np.clip(ua + rng.normal(0.0, 0.08, (nc, d_act)), 0.0, 1.0)
    fit = eval_pop(u)

    # Stage 1: Vectorized Differential Evolution (DE/current-to-best/1/bin) for 140 gens
    n_gens = 140
    idx_c = np.arange(nc)[:, None]
    for gen in range(n_gens):
        best_i = np.argmax(fit, axis=1)
        u_best = u[np.arange(nc), best_i][:, None, :]  # (nc, 1, d_act)
        r1 = rng.integers(0, P, (nc, P))
        r2 = rng.integers(0, P, (nc, P))
        F = rng.uniform(0.35, 0.85, (nc, P, 1))
        CR = 0.85
        mutant = u + F * (u_best - u) + F * (u[idx_c, r1] - u[idx_c, r2])
        # Reflect/clip into [0,1]
        mutant = np.clip(mutant, 0.0, 1.0)
        cross = rng.random((nc, P, d_act)) < CR
        j_rand = rng.integers(0, d_act, (nc, P))
        cross[idx_c, np.arange(P)[None, :], j_rand] = True
        trial = np.where(cross, mutant, u)
        tfit = eval_pop(trial)
        better = tfit > fit
        u[better] = trial[better]
        fit[better] = tfit[better]

    # Stage 2: Extract best per cell + 3 rounds of neighbor warm-start & multi-scale local search
    best_i = np.argmax(fit, axis=1)
    u_opt = u[np.arange(nc), best_i].copy()
    f_opt = fit[np.arange(nc), best_i].copy()

    # Map (ik, im) -> cell index
    grid_idx = {}
    for ci, (kp, ms, ik, im) in enumerate(cells):
        if ik == -1:
            for k2 in range(len(KP_VALS)):
                grid_idx[(k2, im)] = ci
        else:
            grid_idx[(ik, im)] = ci

    for round_i in range(3):
        # Gather neighbor proposals (up to 8 neighbors + current) -> shape (nc, 9, d_act)
        cand = np.repeat(u_opt[:, None, :], 9, axis=1)
        for ci, (kp, ms, ik, im) in enumerate(cells):
            if ik == -1:
                continue
            slot = 1
            for dik in (-1, 0, 1):
                for dim in (-1, 0, 1):
                    if dik == 0 and dim == 0:
                        continue
                    nik, nim = ik + dik, im + dim
                    if 0 <= nik < len(KP_VALS) and 0 <= nim < len(MS_VALS):
                        cand[ci, slot] = u_opt[grid_idx[(nik, nim)]]
                    slot += 1
        cfit = eval_pop(cand)
        bi = np.argmax(cfit, axis=1)
        bf = cfit[np.arange(nc), bi]
        take = bf > f_opt
        u_opt[take] = cand[take, bi[take]]
        f_opt[take] = bf[take]

        # Vectorized local random pattern search around u_opt
        for scale in np.geomspace(0.05 / (round_i + 1), 0.0004, 48):
            K = 16
            step = rng.normal(0.0, scale, (nc, K, d_act))
            # Half full-vector, half single/pair-coordinate
            mask = rng.random((nc, K // 2, d_act)) < (2.0 / d_act)
            j1 = rng.integers(0, d_act, (nc, K // 2))
            mask[np.arange(nc)[:, None], np.arange(K // 2)[None, :], j1] = True
            step[:, K // 2 :, :] *= mask
            trial = np.clip(u_opt[:, None, :] + step, 0.0, 1.0)
            tfit = eval_pop(trial)
            bi = np.argmax(tfit, axis=1)
            bf = tfit[np.arange(nc), bi]
            take = bf > f_opt
            u_opt[take] = trial[take, bi[take]]
            f_opt[take] = bf[take]

    # Stage 3: Exact SciPy Powell polish on every cell (strictly inside [0, 1]^d_act)
    bounds_u = [(0.0, 1.0)] * d_act
    for ci in range(nc):
        def neg_ll(u_vec):
            u_c = np.clip(u_vec, 0.0, 1.0)[None, :]
            return -float(eval_fn(build_10d(u_c, ci))[0])
        res = minimize(
            neg_ll,
            u_opt[ci],
            method="Powell",
            bounds=bounds_u,
            options=dict(xtol=1e-4, ftol=1e-5, maxiter=200),
        )
        val = -float(res.fun)
        if np.isfinite(val) and val > f_opt[ci]:
            u_opt[ci] = np.clip(res.x, 0.0, 1.0)
            f_opt[ci] = val

    # Final neighbor propagation after Powell to catch any single-cell local minimum
    cand = np.repeat(u_opt[:, None, :], 9, axis=1)
    for ci, (kp, ms, ik, im) in enumerate(cells):
        if ik == -1:
            continue
        slot = 1
        for dik in (-1, 0, 1):
            for dim in (-1, 0, 1):
                if dik == 0 and dim == 0:
                    continue
                nik, nim = ik + dik, im + dim
                if 0 <= nik < len(KP_VALS) and 0 <= nim < len(MS_VALS):
                    cand[ci, slot] = u_opt[grid_idx[(nik, nim)]]
                slot += 1
    cfit = eval_pop(cand)
    bi = np.argmax(cfit, axis=1)
    bf = cfit[np.arange(nc), bi]
    improved = np.flatnonzero(bf > f_opt + 1e-6)
    for ci in improved:
        u_opt[ci] = cand[ci, bi[ci]]
        f_opt[ci] = bf[ci]
        def neg_ll(u_vec):
            u_c = np.clip(u_vec, 0.0, 1.0)[None, :]
            return -float(eval_fn(build_10d(u_c, ci))[0])
        res = minimize(
            neg_ll, u_opt[ci], method="Powell", bounds=bounds_u,
            options=dict(xtol=1e-4, ftol=1e-5, maxiter=150),
        )
        val = -float(res.fun)
        if np.isfinite(val) and val > f_opt[ci]:
            u_opt[ci] = np.clip(res.x, 0.0, 1.0)
            f_opt[ci] = val

    # Verify PL row invariance across all 16 kp values
    pl_ci = grid_idx[(0, pl_ms_idx)]
    pl_astro = base_astro.copy()
    pl_astro[active] = lo_a + u_opt[pl_ci] * span_a
    pl_row_x = np.column_stack([
        np.tile(pl_astro, (len(KP_VALS), 1)),
        np.asarray(KP_VALS),
        np.full(len(KP_VALS), 0.968),
    ])
    pl_row_vals = eval_fn(pl_row_x)
    lnL_pl = float(pl_row_vals.max())
    pl_spread = float(pl_row_vals.max() - pl_row_vals.min())

    # Assemble full 16x12 output grid
    grid_rows = []
    full_matrix = np.zeros((len(MS_VALS), len(KP_VALS)), dtype=float)
    n_boundary = 0
    for im, ms in enumerate(MS_VALS):
        for ik, kp in enumerate(KP_VALS):
            ci = grid_idx[(ik, im)]
            astro = base_astro.copy()
            astro[active] = lo_a + u_opt[ci] * span_a
            x10 = np.r_[astro, kp, ms][None, :]
            val = float(eval_fn(x10)[0])
            full_matrix[im, ik] = val
            hits = []
            for d_idx in active:
                if min(astro[d_idx] - lo[d_idx], hi[d_idx] - astro[d_idx]) <= 1e-4 * (hi[d_idx] - lo[d_idx]):
                    hits.append(NAMES[d_idx])
            if hits:
                n_boundary += 1
            row = dict(
                kp=float(kp),
                ms=float(ms),
                lnL_refit=val,
                delta_pl=round(val - lnL_pl, 6),
                boundary_hits=hits,
                nuisance={NAMES[d_idx]: float(astro[d_idx]) for d_idx in active},
            )
            grid_rows.append(row)

    grid_max = float(full_matrix.max())
    for row in grid_rows:
        row["delta_grid"] = round(row["lnL_refit"] - grid_max, 6)

    # Compute exact log-kp interpolated delta_pl = -2 crossings for each ms >= 1.25
    crossings_pl = {}
    crossings_grid = {}
    log_kp = np.log10(KP_VALS)
    for im, ms in enumerate(MS_VALS):
        if ms <= 1.0:
            continue
        for label, offset, store in (
            ("pl", lnL_pl, crossings_pl),
            ("grid", grid_max, crossings_grid),
        ):
            d = full_matrix[im] - offset
            # Find highest kp where d crosses -2 from below to above
            kc = None
            interval = None
            if np.all(d <= -2.0):
                kc = ">30.0"
            elif d[0] > -2.0:
                kc = "<1.0"
            else:
                for ik in range(len(KP_VALS) - 1):
                    if d[ik] <= -2.0 and d[ik + 1] > -2.0:
                        t = (-2.0 - d[ik]) / (d[ik + 1] - d[ik])
                        kc = round(float(10.0 ** (log_kp[ik] + t * (log_kp[ik + 1] - log_kp[ik]))), 3)
                        interval = [KP_VALS[ik], KP_VALS[ik + 1]]
            store[str(ms)] = dict(kp_crit_log_interp=kc, bracket=interval)

    elapsed = round(time.time() - t0, 1)
    print(
        f"[{tier}] done in {elapsed}s | lnL_pl={lnL_pl:.4f} max_minus_pl={grid_max-lnL_pl:+.4f} "
        f"pl_spread={pl_spread:.2e} n_bound={n_boundary}/{len(grid_rows)} | "
        f"kp_crit(pl,-2) ms=2.0:{crossings_pl['2.0']['kp_crit_log_interp']} "
        f"ms=2.5:{crossings_pl['2.5']['kp_crit_log_interp']} "
        f"ms=3.0:{crossings_pl['3.0']['kp_crit_log_interp']}",
        flush=True,
    )
    return dict(
        tier=tier,
        active_dims=active.tolist(),
        active_names=[NAMES[i] for i in active],
        lnL_pl=lnL_pl,
        pl_row_spread=pl_spread,
        lnL_grid_max=grid_max,
        max_minus_pl=round(grid_max - lnL_pl, 6),
        n_at_boundary=n_boundary,
        n_cells=len(grid_rows),
        n_pl_gt_m2=int(np.sum(full_matrix - lnL_pl > -2.0)),
        n_grid_gt_m2=int(np.sum(full_matrix - grid_max > -2.0)),
        crossings_delta_pl_m2=crossings_pl,
        crossings_delta_grid_m2=crossings_grid,
        elapsed_sec=elapsed,
        cells=grid_rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--out", type=Path, default=QA / "unified_profile_scan.json")
    a = p.parse_args()

    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    like = Likelihood(device=a.device)
    plan = json.loads((INPUTS / "native_plan.json").read_text())
    th_pl1 = np.asarray(plan["cases"][0]["theta"], dtype=float)
    th_pl2 = np.asarray(plan["cases"][1]["theta"], dtype=float)
    assert plan["cases"][0]["label"] == "D1_pl_0"
    assert plan["cases"][1]["label"] == "D1_pl_1"

    mock_pl1 = like.model.predict_ps_and_sig(th_pl1[None])[0][0]
    mock_pl2 = like.model.predict_ps_and_sig(th_pl2[None])[0][0]

    # Collect diverse anchor astros from pilot.npz + PL 1 + PL 2 + Park fiducial
    with np.load(INPUTS / "pilot.npz") as pil:
        pl_pil = np.unique(pil["pl"][:, :8], axis=0)
    rng0 = np.random.default_rng(12345)
    pick = rng0.choice(len(pl_pil), min(10, len(pl_pil)), replace=False)
    anchors = [th_pl1[:8], th_pl2[:8], like.ref["truth_pl"][:8], *pl_pil[pick]]

    tiers = {}
    tiers["lf"] = optimize_grid(like, "lf", th_pl1[:8], anchors, seed=202612221)
    tiers["d0"] = optimize_grid(like, "d0", th_pl1[:8], anchors, seed=202612222)
    tiers["d0_hera_pl1_norm"] = optimize_grid(
        like, "d0_hera_pl1_norm", th_pl1[:8], anchors, mock_ps=mock_pl1, fixed_var_ref=None, seed=202612223
    )
    tiers["d0_hera_pl2_norm"] = optimize_grid(
        like, "d0_hera_pl2_norm", th_pl2[:8], anchors, mock_ps=mock_pl2, fixed_var_ref=None, seed=202612224
    )
    tiers["d0_hera_pl1_fixedcov"] = optimize_grid(
        like, "d0_hera_pl1_fixedcov", th_pl1[:8], anchors, mock_ps=mock_pl1, fixed_var_ref=mock_pl1, seed=202612225
    )

    out = dict(
        grid_kp=KP_VALS,
        grid_ms=MS_VALS,
        pl_width=float(like.model.pl_width),
        pl1_theta=th_pl1.tolist(),
        pl2_theta=th_pl2.tolist(),
        likelihood_spec="Exact main-chain Likelihood.components: 34-pt HST+JWST UV LF + Planck 2018 asymmetric tau_e (0.0544 +0.0070/-0.0081) + McGreer+15 xHI(5.9) + HERA-272",
        sources={
            n: sha(INPUTS / n)
            for n in (
                "native_plan.json",
                "v4_inference.npz",
                "ref_bundle_v3.npz",
                "uvlf_10d_hst_jwst34_table.npz",
            )
        },
        tiers=tiers,
    )
    write_json(a.out, out)
    print("Wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
