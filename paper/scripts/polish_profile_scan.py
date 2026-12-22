"""Fast batched-GPU homotopy continuation polish for unified_profile_scan.json.

Supports running a single tier via --tier <name> in ~60-90s on 1 GPU, or merging
per-tier outputs via --merge. Uses vectorized GPU multi-scale search across
neighbor/extrapolated starts in 4 homotopy sweeps (outward, inward, outward,
dip-repair), with targeted SciPy Powell only on any remaining dip cells.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
import torch

from forecast import Likelihood
from products import QA, write_json
from unified_profile_scan import KP_VALS, MS_VALS, NAMES, make_evaluator


def extract_u_grid(tier_dict, active, lo, hi):
    nk, nm = len(KP_VALS), len(MS_VALS)
    u = np.zeros((nm, nk, len(active)), dtype=float)
    lo_a, span_a = lo[active], hi[active] - lo[active]
    kp_map = {k: i for i, k in enumerate(KP_VALS)}
    ms_map = {m: i for i, m in enumerate(MS_VALS)}
    for c in tier_dict["cells"]:
        im, ik = ms_map[c["ms"]], kp_map[c["kp"]]
        vec = np.array([c["nuisance"][NAMES[d]] for d in active], dtype=float)
        u[im, ik] = np.clip((vec - lo_a) / span_a, 0.0, 1.0)
    return u


def polish_tier(like, tier, base_astro, init_u_grid, mock_ps=None, fixed_var_ref=None, seed=20261223):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    eval_fn, active = make_evaluator(like, tier, mock_ps=mock_ps, fixed_var_ref=fixed_var_ref)
    active = np.asarray(active, dtype=int)
    d_act = len(active)
    lo = like.ref["lo"][:8].copy()
    hi = like.ref["hi"][:8].copy()
    lo_a, hi_a = lo[active], hi[active]
    span_a = hi_a - lo_a

    nk, nm = len(KP_VALS), len(MS_VALS)
    pl_im = MS_VALS.index(0.968)

    def make_10d(u_arr, kp_val, ms_val):
        u_arr = np.atleast_2d(u_arr)
        x = np.broadcast_to(base_astro, (len(u_arr), 8)).copy()
        x[:, active] = lo_a + np.clip(u_arr, 0.0, 1.0) * span_a
        return np.column_stack([x, np.full(len(u_arr), kp_val), np.full(len(u_arr), ms_val)])

    def eval_cell(u_arr, kp_val, ms_val):
        x = make_10d(u_arr, kp_val, ms_val)
        if len(x) <= 4096:
            return eval_fn(x)
        out = np.empty(len(x), dtype=float)
        for i in range(0, len(x), 4096):
            out[i : i + 4096] = eval_fn(x[i : i + 4096])
        return out

    u_grid = np.clip(init_u_grid.copy(), 0.0, 1.0)
    f_grid = np.full((nm, nk), -np.inf, dtype=float)
    for im, ms in enumerate(MS_VALS):
        for ik, kp in enumerate(KP_VALS):
            f_grid[im, ik] = float(eval_cell(u_grid[im, ik], kp, ms)[0])

    def refine_batched(kp_val, ms_val, start_list, n_steps=40, n_top=4, K=48):
        cands = np.unique(np.round(np.clip(np.asarray(start_list), 0.0, 1.0), 6), axis=0)
        vals = eval_cell(cands, kp_val, ms_val)
        order = np.argsort(-vals)
        top_u = cands[order[: min(n_top, len(order))]].copy()
        top_f = vals[order[: min(n_top, len(order))]].copy()
        M = len(top_u)
        for scale in np.geomspace(0.08, 0.00025, n_steps):
            step = rng.normal(0.0, scale, (M, K, d_act))
            # Half full-vector, quarter 2-coord, quarter 1-coord axis-aligned
            q1 = K // 2
            q2 = (3 * K) // 4
            mask2 = rng.random((M, q2 - q1, d_act)) < (2.0 / d_act)
            j2 = rng.integers(0, d_act, (M, q2 - q1))
            mask2[np.arange(M)[:, None], np.arange(q2 - q1)[None, :], j2] = True
            step[:, q1:q2, :] *= mask2
            mask1 = np.zeros((M, K - q2, d_act), dtype=float)
            j1 = rng.integers(0, d_act, (M, K - q2))
            mask1[np.arange(M)[:, None], np.arange(K - q2)[None, :], j1] = 1.0
            step[:, q2:, :] *= mask1
            trial = np.clip(top_u[:, None, :] + step, 0.0, 1.0)
            tf = eval_cell(trial.reshape(-1, d_act), kp_val, ms_val).reshape(M, K)
            bi = np.argmax(tf, axis=1)
            bf = tf[np.arange(M), bi]
            take = bf > top_f
            top_u[take] = trial[take, bi[take]]
            top_f[take] = bf[take]
        bi = int(np.argmax(top_f))
        return top_u[bi], float(top_f[bi])

    # Step 0: Thorough PL row optimization
    pl_starts = [u_grid[pl_im, ik] for ik in range(nk)]
    pl_starts.append(np.clip((base_astro[active] - lo_a) / span_a, 0.0, 1.0))
    for _ in range(16):
        pl_starts.append(np.clip((base_astro[active] - lo_a) / span_a + rng.normal(0.0, 0.12, d_act), 0.0, 1.0))
    u_pl, f_pl = refine_batched(10.0, 0.968, pl_starts, n_steps=70, n_top=8, K=64)
    # One Powell polish on PL row only
    res_pl = minimize(
        lambda uv: -float(eval_cell(np.clip(uv, 0.0, 1.0), 10.0, 0.968)[0]),
        u_pl, method="Powell", bounds=[(0.0, 1.0)] * d_act,
        options=dict(xtol=1e-4, ftol=1e-5, maxiter=120),
    )
    if np.isfinite(-res_pl.fun) and -res_pl.fun > f_pl:
        u_pl = np.clip(res_pl.x, 0.0, 1.0)
        f_pl = float(-res_pl.fun)
    u_grid[pl_im, :] = u_pl
    f_grid[pl_im, :] = f_pl

    ms_out = list(range(pl_im + 1, nm)) + list(range(pl_im - 1, -1, -1))
    kp_rl = list(range(nk - 1, -1, -1))
    kp_lr = list(range(nk))

    def sweep(ms_seq, kp_seq, n_steps, n_top=4, K=48):
        n_imp = 0
        for im in ms_seq:
            ms = MS_VALS[im]
            for ik in kp_seq:
                kp = KP_VALS[ik]
                starts = [u_grid[im, ik], u_pl]
                for dim in (-1, 0, 1):
                    for dik in (-1, 0, 1):
                        if dim == 0 and dik == 0:
                            continue
                        nim, nik = im + dim, ik + dik
                        if 0 <= nim < nm and 0 <= nik < nk:
                            starts.append(u_grid[nim, nik])
                if ik + 2 < nk:
                    starts.append(np.clip(2.0 * u_grid[im, ik + 1] - u_grid[im, ik + 2], 0.0, 1.0))
                if im > pl_im + 1:
                    starts.append(np.clip(2.0 * u_grid[im - 1, ik] - u_grid[im - 2, ik], 0.0, 1.0))
                u_new, f_new = refine_batched(kp, ms, starts, n_steps=n_steps, n_top=n_top, K=K)
                if f_new > f_grid[im, ik] + 1e-6:
                    u_grid[im, ik] = u_new
                    f_grid[im, ik] = f_new
                    n_imp += 1
        return n_imp

    # 3 full homotopy sweeps (fast batched GPU ~20s per sweep!)
    n1 = sweep(ms_out, kp_rl, n_steps=38, n_top=5, K=48)
    n2 = sweep(list(reversed(ms_out)), kp_lr, n_steps=30, n_top=4, K=48)
    n3 = sweep(ms_out, kp_rl, n_steps=32, n_top=4, K=48)

    # Targeted dip repair (any cell lower than its monotonic upper envelope by >0.15)
    n_repaired = 0
    for _ in range(4):
        dips = []
        for im in range(nm):
            if im == pl_im:
                continue
            for ik in range(nk):
                fc = f_grid[im, ik]
                bad = False
                if 0 < ik < nk - 1 and fc < min(f_grid[im, ik - 1], f_grid[im, ik + 1]) - 0.15:
                    bad = True
                if im > pl_im and ik > 0 and fc < f_grid[im, ik - 1] - 0.25:
                    # Moving to larger kp (closer to PL) should generally not drop sharply
                    bad = True
                if 0 < im < nm - 1 and fc < min(f_grid[im - 1, ik], f_grid[im + 1, ik]) - 0.15:
                    bad = True
                if bad:
                    dips.append((im, ik))
        if not dips:
            break
        fixed = 0
        for im, ik in dips:
            kp, ms = KP_VALS[ik], MS_VALS[im]
            starts = [u_grid[im, ik], u_pl]
            for dim in (-1, 0, 1):
                for dik in (-1, 0, 1):
                    nim, nik = im + dim, ik + dik
                    if 0 <= nim < nm and 0 <= nik < nk:
                        starts.append(u_grid[nim, nik])
            if 0 < ik < nk - 1:
                starts.append(0.5 * (u_grid[im, ik - 1] + u_grid[im, ik + 1]))
            base_s = list(starts)
            for s in base_s[:8]:
                starts.append(np.clip(s + rng.normal(0.0, 0.05, d_act), 0.0, 1.0))
            u_new, f_new = refine_batched(kp, ms, starts, n_steps=64, n_top=8, K=64)
            # Local Powell on flagged dip cell only
            res = minimize(
                lambda uv: -float(eval_cell(np.clip(uv, 0.0, 1.0), kp, ms)[0]),
                u_new, method="Powell", bounds=[(0.0, 1.0)] * d_act,
                options=dict(xtol=1e-4, ftol=1e-4, maxiter=80),
            )
            if np.isfinite(-res.fun) and -res.fun > f_new:
                u_new = np.clip(res.x, 0.0, 1.0)
                f_new = float(-res.fun)
            if f_new > f_grid[im, ik] + 1e-4:
                u_grid[im, ik] = u_new
                f_grid[im, ik] = f_new
                fixed += 1
                n_repaired += 1
        if fixed == 0:
            break

    # Verify PL row invariance
    pl_astro = base_astro.copy()
    pl_astro[active] = lo_a + u_pl * span_a
    pl_row_x = np.column_stack([np.tile(pl_astro, (nk, 1)), np.asarray(KP_VALS), np.full(nk, 0.968)])
    pl_row_vals = eval_fn(pl_row_x)
    lnL_pl = float(pl_row_vals.max())
    pl_spread = float(pl_row_vals.max() - pl_row_vals.min())

    grid_rows = []
    n_boundary = 0
    for im, ms in enumerate(MS_VALS):
        for ik, kp in enumerate(KP_VALS):
            astro = base_astro.copy()
            astro[active] = lo_a + u_grid[im, ik] * span_a
            val = float(eval_cell(u_grid[im, ik], kp, ms)[0])
            f_grid[im, ik] = val
            hits = [
                NAMES[d_idx]
                for d_idx in active
                if min(astro[d_idx] - lo[d_idx], hi[d_idx] - astro[d_idx]) <= 1e-4 * (hi[d_idx] - lo[d_idx])
            ]
            if hits:
                n_boundary += 1
            grid_rows.append(
                dict(
                    kp=float(kp),
                    ms=float(ms),
                    lnL_refit=val,
                    delta_pl=round(val - lnL_pl, 6),
                    boundary_hits=hits,
                    nuisance={NAMES[d_idx]: float(astro[d_idx]) for d_idx in active},
                )
            )

    grid_max = float(f_grid.max())
    for row in grid_rows:
        row["delta_grid"] = round(row["lnL_refit"] - grid_max, 6)

    crossings_pl, crossings_grid = {}, {}
    log_kp = np.log10(KP_VALS)
    for im, ms in enumerate(MS_VALS):
        if ms <= 1.0:
            continue
        for offset, store in ((lnL_pl, crossings_pl), (grid_max, crossings_grid)):
            d = f_grid[im] - offset
            kc, interval = None, None
            if np.all(d <= -2.0):
                kc = ">30.0"
            elif d[0] > -2.0:
                kc = "<1.0"
            else:
                for ik in range(nk - 1):
                    if d[ik] <= -2.0 and d[ik + 1] > -2.0:
                        t = (-2.0 - d[ik]) / (d[ik + 1] - d[ik])
                        kc = round(float(10.0 ** (log_kp[ik] + t * (log_kp[ik + 1] - log_kp[ik]))), 3)
                        interval = [KP_VALS[ik], KP_VALS[ik + 1]]
            store[str(ms)] = dict(kp_crit_log_interp=kc, bracket=interval)

    elapsed = round(time.time() - t0, 1)
    print(
        f"[POLISH {tier}] {elapsed}s (imp={n1}/{n2}/{n3}, rep={n_repaired}) | lnL_pl={lnL_pl:.4f} max-pl={grid_max-lnL_pl:+.4f} "
        f"pl_spread={pl_spread:.2e} | kp_crit(-2) ms=2.0:{crossings_pl['2.0']['kp_crit_log_interp']} "
        f"ms=2.5:{crossings_pl['2.5']['kp_crit_log_interp']} ms=3.0:{crossings_pl['3.0']['kp_crit_log_interp']}",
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
        n_pl_gt_m2=int(np.sum(f_grid - lnL_pl > -2.0)),
        n_grid_gt_m2=int(np.sum(f_grid - grid_max > -2.0)),
        crossings_delta_pl_m2=crossings_pl,
        crossings_delta_grid_m2=crossings_grid,
        elapsed_sec=elapsed,
        cells=grid_rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--src", type=Path, default=QA / "unified_profile_scan.json")
    p.add_argument("--tier", required=True, choices=(
        "d0_hera_pl1_norm", "d0_hera_pl2_norm", "d0_hera_pl1_fixedcov", "d0_hera_park_norm", "merge"
    ))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    prev = json.loads(a.src.read_text())
    if a.tier == "merge":
        for k in ("d0_hera_pl1_norm", "d0_hera_pl2_norm", "d0_hera_pl1_fixedcov", "d0_hera_park_norm"):
            pf = QA / f"polished_{k}.json"
            if pf.exists():
                prev["tiers"][k] = json.loads(pf.read_text())
        prev["homotopy_polished"] = True
        write_json(a.out or a.src, prev)
        print("MERGED_OK", flush=True)
        return

    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    like = Likelihood(device=a.device)
    lo, hi = like.ref["lo"][:8], like.ref["hi"][:8]
    th_pl1 = np.asarray(prev["pl1_theta"], dtype=float)
    th_pl2 = np.asarray(prev["pl2_theta"], dtype=float)
    th_park = np.asarray(like.ref["truth_pl"], dtype=float)
    cfg = {
        "d0_hera_pl1_norm": (th_pl1, None, "d0_hera_pl1_norm", 202612231),
        "d0_hera_pl2_norm": (th_pl2, None, "d0_hera_pl2_norm", 202612232),
        "d0_hera_pl1_fixedcov": (th_pl1, True, "d0_hera_pl1_fixedcov", 202612233),
        "d0_hera_park_norm": (th_park, None, "d0_hera_pl1_norm", 202612234),
    }
    th_ref, is_fixed, init_key, seed = cfg[a.tier]
    mps = like.model.predict_ps_and_sig(th_ref[None])[0][0]
    fref = mps if is_fixed else None
    u0 = extract_u_grid(prev["tiers"][init_key], np.arange(8), lo, hi)
    res = polish_tier(like, a.tier, th_ref[:8], u0, mock_ps=mps, fixed_var_ref=fref, seed=seed)
    out_path = a.out or (QA / f"polished_{a.tier}.json")
    write_json(out_path, res)


if __name__ == "__main__":
    main()
