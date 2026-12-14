"""Frozen tabulated UVLF evaluator from the production 10D inference package."""
import numpy as np
from scipy.interpolate import CubicSpline, InterpolatedUnivariateSpline

LN10 = np.log(10.0)


def _catmull_weights(t):
    """Catmull-Rom / Keys cubic (a=-0.5) 4-tap weights for fractional t in [0, 1]."""
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    return w0, w1, w2, w3


class FastUVLF10D:
    """Fast vectorized 10D native UV LF log-likelihood."""

    def __init__(self, table_path):
        d = np.load(table_path)
        self.logkp_grid = np.asarray(d['logkp_grid'], dtype=np.float64)
        self.ms_grid = np.asarray(d['ms_grid'], dtype=np.float64)
        self.z = np.asarray(d['redshifts'], dtype=np.float64)
        self.nz = len(self.z)
        self.muv_ref = np.asarray(d['muv_ref'], dtype=np.float64)
        self.mass_ref = np.asarray(d['mass_ref'], dtype=np.float64)
        self.lphi_ref = np.asarray(d['log10phi_ref'], dtype=np.float64)
        self.nkp = len(self.logkp_grid)
        self.nms = len(self.ms_grid)
        self.dkp = float(self.logkp_grid[1] - self.logkp_grid[0])
        self.dms = float(self.ms_grid[1] - self.ms_grid[0])

        # Pad lphi_ref by 1 cell via linear boundary extrapolation for Catmull-Rom 4-tap lookup
        lp = self.lphi_ref
        pad_x = np.concatenate([
            (2.0 * lp[0:1] - lp[1:2]),
            lp,
            (2.0 * lp[-1:] - lp[-2:-1]),
        ], axis=0)
        self.lphi_pad = np.concatenate([
            (2.0 * pad_x[:, 0:1] - pad_x[:, 1:2]),
            pad_x,
            (2.0 * pad_x[:, -1:] - pad_x[:, -2:-1]),
        ], axis=1)  # (nkp+2, nms+2, nz, 100)

        self.mturn_ref = 10.0 ** float(d['ref_th8'][4])
        self.fstar10_ref = 10.0 ** float(d['ref_th8'][0])
        self.tstar_ref = float(d['ref_th8'][5])
        self.dmuv_dlnM_ref = 2.5 / LN10
        self.lnM_grid = np.linspace(np.log(1e6 * 0.999), np.log(1e16 * 1.001), 100)
        self.lnM_param = np.linspace(np.log(1e6), np.log(1e16), 100)
        dl = 5e-6
        cs_eye = CubicSpline(self.lnM_grid, np.eye(100), axis=0, bc_type='not-a-knot')
        self.M_deriv = np.ascontiguousarray((cs_eye(self.lnM_param + dl) - cs_eye(self.lnM_param - dl)) / (2.0 * dl))  # (100, 100)
        rel_knots = np.array([-3.0, -2.0, 8.0, 9.0, 10.0, 11.0, 12.0])
        rel_eval = np.arange(-1.0, 8.0)
        self.M_smooth = np.ascontiguousarray(CubicSpline(rel_knots, np.eye(7), axis=0, bc_type='natural')(rel_eval))  # (9, 7)
        self.lphi_pad_flat = np.ascontiguousarray(self.lphi_pad.reshape(self.nkp + 2, self.nms + 2, -1))
        self.ln_mh10 = np.log(self.mass_ref[0] / 1e10)
        self.ln_mp10 = np.log(np.exp(self.lnM_grid) / 1e10)

        from types import SimpleNamespace
        self.ds = []
        for i in range(int(d['n_ds'])):
            muv = np.asarray(d[f'ds_{i}_muv'], dtype=np.float64)
            phi = np.asarray(d[f'ds_{i}_phi'], dtype=np.float64)
            sig = np.asarray(d[f'ds_{i}_sigma'], dtype=np.float64)
            sel = muv > -20.0
            self.ds.append(SimpleNamespace(
                redshift=float(d[f'ds_{i}_z']),
                z_idx=int(list(self.z).index(float(d[f'ds_{i}_z']))),
                muv=muv, phi=phi, sigma=sig, sel=sel,
                obs_sel=np.ascontiguousarray(muv[sel]),
                phi_sel=np.ascontiguousarray(phi[sel]),
                sig_sel=np.ascontiguousarray(sig[sel]),
            ))

    def _interp_lphi_ref(self, logkp, ms):
        """Vectorized Catmull-Rom bicubic interpolation with bilinear fallback at -30 boundaries."""
        u = np.clip((logkp - self.logkp_grid[0]) / self.dkp, 0.0, self.nkp - 1.0 - 1e-12)
        v = np.clip((ms - self.ms_grid[0]) / self.dms, 0.0, self.nms - 1.0 - 1e-12)
        ix = u.astype(np.int64)
        iy = v.astype(np.int64)
        tx = u - ix
        ty = v - iy
        wx = _catmull_weights(tx)  # 4 arrays of (B,)
        wy = _catmull_weights(ty)

        # Evaluate 4x4 stencil cleanly on flattened (400,) axis
        B = len(logkp)
        wx4 = np.stack(wx, axis=1)  # (B, 4)
        wy4 = np.stack(wy, axis=1)  # (B, 4)
        w16 = (wx4[:, :, None] * wy4[:, None, :]).reshape(B, 16)
        dx16 = np.repeat(np.arange(4), 4)[None, :]
        dy16 = np.tile(np.arange(4), 4)[None, :]
        patch16 = self.lphi_pad_flat[ix[:, None] + dx16, iy[:, None] + dy16]  # (B, 16, 400)
        out_bic = np.einsum('bk,bkc->bc', w16, patch16).reshape(B, self.nz, 100)
        any_floor = np.any(patch16 <= -30.0, axis=1).reshape(B, self.nz, 100)

        # Bilinear fallback where any 4x4 stencil point touches -30 floor
        if any_floor.any():
            c00 = self.lphi_ref[ix, iy]
            c10 = self.lphi_ref[ix + 1, iy]
            c01 = self.lphi_ref[ix, iy + 1]
            c11 = self.lphi_ref[ix + 1, iy + 1]
            tx3 = tx[:, None, None]
            ty3 = ty[:, None, None]
            out_bil = (
                (1.0 - tx3) * (1.0 - ty3) * c00
                + tx3 * (1.0 - ty3) * c10
                + (1.0 - tx3) * ty3 * c01
                + tx3 * ty3 * c11
            )
            all_floor = (c00 <= -30.0) & (c10 <= -30.0) & (c01 <= -30.0) & (c11 <= -30.0)
            out_bil = np.where(all_floor, -30.0, out_bil)
            out_bic = np.where(any_floor, out_bil, out_bic)
        return np.where(out_bic <= -30.0, -30.0, out_bic)

    def _eval_dataset_fast(self, ds, x_all, y_all, mh_desc, mturn):
        """Evaluate one redshift dataset across batch B using vectorized 4-pt cubic + rare floor fallback."""
        # Note x_all, y_all have shape (B, 100) sorted DESCENDING in M_h so x is ASCENDING in M_uv
        B = len(x_all)
        obs = ds.obs_sel  # (K,)
        # Reversed mass order gives M_uv ascending (checked below cleanly)
        xr = x_all[:, ::-1]
        yr = y_all[:, ::-1]
        mono_ok = np.all(np.diff(xr, axis=1) > 0.0, axis=1)

        # Interior check against good (> -30) region
        good = yr > -30.0
        n_good = good.sum(axis=1)
        # Valid fast path: monotonic ascending, >=4 good points, NO internal -30 gaps in good, and all obs strictly inside [min_good, max_good]
        # Replace non-good x with +/- inf to find min/max good quickly:
        x_good_min = np.where(good, xr, np.inf).min(axis=1)
        x_good_max = np.where(good, xr, -np.inf).max(axis=1)
        all_inside = mono_ok & (n_good >= 4) & (obs[0] >= x_good_min) & (obs[-1] <= x_good_max)
        # Check obs min/max properly (obs might not be sorted):
        obs_min, obs_max = float(obs.min()), float(obs.max())
        all_inside = mono_ok & (n_good >= 4) & (obs_min >= x_good_min) & (obs_max <= x_good_max)

        # Vectorized 4-point Lagrange cubic for all rows where all_inside AND all 4 bracketing knots are good!
        ll = np.empty(B, dtype=np.float64)
        fast_idx = np.flatnonzero(all_inside)
        slow_mask = ~all_inside

        if len(fast_idx) > 0:
            xf = xr[fast_idx]  # (Bf, 100)
            yf = yr[fast_idx]  # (Bf, 100)
            gf = good[fast_idx]
            Bf = len(fast_idx)
            # Vectorized interval search for (Bf, K): compare xf[:, :, None] <= obs[None, None, :]
            # Sum of True gives insertion index a in [0..100]
            a = np.sum(xf[:, :, None] <= obs[None, None, :], axis=1)  # (Bf, K)
            # 4-pt stencil indices [i0, i1, i2, i3] clipped to [0..99]
            i0 = np.clip(a - 2, 0, 96)
            i1 = i0 + 1
            i2 = i0 + 2
            i3 = i0 + 3
            bi = np.arange(Bf)[:, None]
            knots_good = gf[bi, i0] & gf[bi, i1] & gf[bi, i2] & gf[bi, i3]
            pure_fast = np.all(knots_good, axis=1)
            pf_idx = fast_idx[pure_fast]
            if len(pf_idx) > 0:
                sel_rows = np.flatnonzero(pure_fast)
                x0 = xf[sel_rows[:, None], i0[pure_fast]]
                x1 = xf[sel_rows[:, None], i1[pure_fast]]
                x2 = xf[sel_rows[:, None], i2[pure_fast]]
                x3 = xf[sel_rows[:, None], i3[pure_fast]]
                y0 = yf[sel_rows[:, None], i0[pure_fast]]
                y1 = yf[sel_rows[:, None], i1[pure_fast]]
                y2 = yf[sel_rows[:, None], i2[pure_fast]]
                y3 = yf[sel_rows[:, None], i3[pure_fast]]
                ox = obs[None, :]
                l0 = ((ox - x1) * (ox - x2) * (ox - x3)) / ((x0 - x1) * (x0 - x2) * (x0 - x3))
                l1 = ((ox - x0) * (ox - x2) * (ox - x3)) / ((x1 - x0) * (x1 - x2) * (x1 - x3))
                l2 = ((ox - x0) * (ox - x1) * (ox - x3)) / ((x2 - x0) * (x2 - x1) * (x2 - x3))
                l3 = ((ox - x0) * (ox - x1) * (ox - x2)) / ((x3 - x0) * (x3 - x1) * (x3 - x2))
                lphi_pred = l0 * y0 + l1 * y1 + l2 * y2 + l3 * y3
                pred = 10.0 ** np.clip(lphi_pred, -30.0, 20.0)
                res = (ds.phi_sel[None, :] - pred) / ds.sig_sel[None, :]
                ll[pf_idx] = -0.5 * np.square(res).sum(axis=1)
            # Mark any fast rows whose 4-pt stencil touched a -30 knot for exact slow evaluation
            if (~pure_fast).any():
                slow_mask[fast_idx[~pure_fast]] = True

        # Exact edge/floor evaluation only on slow_mask rows
        for b in np.flatnonzero(slow_mask):
            x_raw = x_all[b]
            y_raw = y_all[b]
            order = np.argsort(x_raw)
            x = x_raw[order]
            y = y_raw[order]
            m = self.mass_ref[0][order]
            mt = float(mturn[b])
            if np.any(np.diff(x) <= 0.0):
                ll[b] = -np.inf
                continue
            gd = y > -30.0
            if int(gd.sum()) < 4:
                ll[b] = -np.inf
                continue
            inside = (obs >= x[gd].min()) & (obs <= x[gd].max())
            pred = np.empty_like(obs)
            if inside.any():
                pred[inside] = 10.0 ** InterpolatedUnivariateSpline(x[gd], y[gd])(obs[inside])
            bad = False
            for k in np.flatnonzero(~inside):
                ak = int(np.searchsorted(x, obs[k]))
                sig_k = float(ds.sig_sel[k])
                if ak == 0 and np.all(y[:2] == -30.0) and np.all(m[:2] >= 1e15) and m[0] > m[1] and ds.redshift >= 6 and (1e-30 / sig_k) < 1e-8:
                    pred[k] = 1e-30
                    continue
                if ak == len(x) and np.all(y[-2:] == -30.0) and np.all(mt / m[-2:] > 70.0) and m[-1] < m[-2] and (1e-30 / sig_k) < 1e-8:
                    pred[k] = 1e-30
                    continue
                if ak == 0 or ak == len(x):
                    bad = True
                    break
                upper = 10.0 ** float(y[ak - 1:ak + 1].max())
                ratio = upper / sig_k
                faint = obs[k] > x[gd].max() and np.all(mt / m[ak - 1:ak + 1] > 40.0)
                bright = obs[k] < x[gd].min() and ds.redshift >= 6 and np.all(m[ak - 1:ak + 1] >= 1e12)
                if not ((faint or bright) and np.any(y[ak - 1:ak + 1] == -30.0) and np.all(y[ak - 1:ak + 1] < -20.0) and ratio < 1e-8):
                    bad = True
                    break
                pred[k] = 10.0 ** float(np.interp(obs[k], x[ak - 1:ak + 1], y[ak - 1:ak + 1]))
            if bad:
                ll[b] = -np.inf
            else:
                res = (ds.phi_sel - pred) / ds.sig_sel
                ll[b] = -0.5 * float(np.square(res).sum())
        return ll

    def loglike_batch(self, theta10):
        th = np.atleast_2d(np.asarray(theta10, dtype=np.float64))
        B = len(th)
        f10 = th[:, 0]
        astar = th[:, 1]
        mturn = 10.0 ** th[:, 4]
        tstar = th[:, 5]
        logkp = np.log10(np.maximum(th[:, 8], 1e-6))
        ms = th[:, 9]

        lphi_base = self._interp_lphi_ref(logkp, ms)
        mh = self.mass_ref[0]
        m_p = np.exp(self.lnM_grid)
        ln10_f10 = (LN10 * f10)[:, None]
        fstar_h = np.minimum(np.exp(np.minimum(ln10_f10 + astar[:, None] * self.ln_mh10[None, :], 0.0)), 1.0)
        fstar_p = np.minimum(np.exp(np.minimum(ln10_f10 + astar[:, None] * self.ln_mp10[None, :], 0.0)), 1.0)

        muv_all = self.muv_ref[None, :, :] - 2.5 * np.log10(
            np.maximum((fstar_h[:, None, :] / self.fstar10_ref) * (self.tstar_ref / tstar[:, None, None]), 1e-300)
        )

        FRACT_ERR = 1e-7
        dmuv_dlnm_all = np.where(fstar_h < 1.0 - FRACT_ERR, 1.0 + astar[:, None], 1.0) * (2.5 / LN10)
        # Vectorized i_unity detection and precomputed linear CubicSpline derivative & smoothing
        cross_pos = (astar > 0.0)[:, None] & (fstar_p >= 1.0 - FRACT_ERR)
        has_pos = cross_pos.any(axis=1)
        iu_pos = np.where(has_pos, np.argmax(cross_pos, axis=1), -1)

        cross_neg = np.zeros_like(fstar_p, dtype=bool)
        cross_neg[:, :-1] = (astar < 0.0)[:, None] & (fstar_p[:, :-1] >= 1.0 - FRACT_ERR) & (fstar_p[:, 1:] < 1.0)
        has_neg = cross_neg.any(axis=1)
        iu_neg = np.where(has_neg, np.argmax(cross_neg, axis=1), -1)

        i_u_arr = np.where(astar > 0.0, iu_pos, np.where(astar < 0.0, iu_neg, -1))
        sm_rows = np.flatnonzero((i_u_arr >= 3) & (i_u_arr <= 87))
        if len(sm_rows) > 0:
            muv_sub = -2.5 * np.log10(np.maximum(m_p[None, :] * fstar_p[sm_rows], 1e-300))
            d_c = np.abs(muv_sub @ self.M_deriv.T) / mh[None, :]  # (Bs, 100)
            iu_s = i_u_arr[sm_rows][:, None]
            knot_idx = iu_s + np.array([-3, -2, 8, 9, 10, 11, 12])[None, :]
            eval_idx = iu_s + np.arange(-1, 8)[None, :]
            rs = np.arange(len(sm_rows))[:, None]
            d_knots = d_c[rs, knot_idx]  # (Bs, 7)
            d_c[rs, eval_idx] = d_knots @ self.M_smooth.T
            dmuv_dlnm_all[sm_rows] = np.maximum(d_c * mh[None, :], 1e-12)

        log10_duty_shift = -((mturn[:, None] - self.mturn_ref) / mh[None, :]) / LN10
        log10_deriv_shift = np.log10(self.dmuv_dlnM_ref / np.maximum(dmuv_dlnm_all, 1e-12))
        lphi_all = lphi_base + log10_duty_shift[:, None, :] + log10_deriv_shift[:, None, :]
        lphi_all = np.where((lphi_base <= -30.0) | (~np.isfinite(lphi_all)) | (lphi_all < -30.0), -30.0, lphi_all)

        mh_desc = mh[::-1]
        total = np.zeros(B, dtype=np.float64)
        for ds in self.ds:
            zi = ds.z_idx
            total += self._eval_dataset_fast(ds, muv_all[:, zi, :], lphi_all[:, zi, :], mh_desc, mturn)
        return np.where(np.isfinite(total), total, -np.inf)
