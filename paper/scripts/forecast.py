"""Portable inference subset of the frozen PL-invariance production run.

The released NumPy arrays contain only the tensors used for inference.
No pickle, training checkout, native extension or GPU is required.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from chunk_pair import ChunkPair
from pl_limit import PLBatch, PLUVLF, WIDTH

from products import INPUTS, PAPER, checked


class FiLM(nn.Module):
    def __init__(self, cond_dim, ch):
        super().__init__()
        self.g = nn.Linear(cond_dim, ch)
        self.b = nn.Linear(cond_dim, ch)

    def forward(self, x, c):
        return x * (1 + self.g(c)[:, :, None, None]) + self.b(c)[:, :, None, None]


class ConvDecoder(nn.Module):
    def __init__(self, nin=10, cond=256, base=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(nin, cond), nn.SiLU(), nn.Linear(cond, cond), nn.SiLU())
        self.to_grid = nn.Linear(cond, base * 4 * 4)
        self.base = base
        self.up1 = nn.ConvTranspose2d(base, base // 2, 4, 2, 1)
        self.f1 = FiLM(cond, base // 2)
        self.up2 = nn.ConvTranspose2d(base // 2, base // 4, 4, 2, 1)
        self.f2 = FiLM(cond, base // 4)
        self.up3 = nn.ConvTranspose2d(base // 4, base // 8, 4, 2, 1)
        self.f3 = FiLM(cond, base // 8)
        self.out = nn.Conv2d(base // 8, 1, 1)

    def forward(self, x):
        c = self.enc(x)
        h = self.to_grid(c).view(-1, self.base, 4, 4)
        h = self.f1(F.silu(self.up1(h)), c)
        h = self.f2(F.silu(self.up2(h)), c)
        h = self.f3(F.silu(self.up3(h)), c)
        return self.out(h).squeeze(1)


class JointModel(nn.Module):
    """Shared encoder with power decoder and neutral-fraction head."""

    def __init__(self, nin=10, cond=256, base=128, nxhi=32):
        super().__init__()
        self.ps = ConvDecoder(nin, cond, base)
        self.xhi = nn.Sequential(
            nn.Linear(cond, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, nxhi),
        )

    def forward(self, x):
        c = self.ps.enc(x)
        h = self.ps.to_grid(c).view(-1, self.ps.base, 4, 4)
        h = self.ps.f1(F.silu(self.ps.up1(h)), c)
        h = self.ps.f2(F.silu(self.ps.up2(h)), c)
        h = self.ps.f3(F.silu(self.ps.up3(h)), c)
        ps = self.ps.out(h).squeeze(1)
        return ps, self.xhi(c)


class Surrogate:
    def __init__(self, root=INPUTS, device="cpu", *, pl_width=WIDTH, consistent_chunks=False):
        self.device = device
        self.pl_width = pl_width
        with np.load(root / "ref_bundle_v3.npz") as data:
            self.ref = dict(data)
        self.chunk_pair = ChunkPair(self.ref, root) if consistent_chunks else None
        self.sigma_obs = self.ref["sigma_obs"]
        self.mask_idx = torch.as_tensor(np.flatnonzero(self.ref["mask_1024"]), device=device)
        with np.load(root / "v4_inference.npz") as data:
            self.oof_bin_floor = data["oof_bin_floor"].astype(float)
            self.ft_floor = float(data["floor"])
            self.gamma_ft = float(data["gamma_ft"])
            for prefix, names in [("ft", ("xm", "xs", "ym", "ys")), ("j", ("xm", "xs", "hm", "hs"))]:
                for name in names:
                    key = f"{prefix}_{name}"
                    setattr(self, key, torch.as_tensor(data[key], dtype=torch.float32, device=device))
                models = []
                for i in range(8):
                    model = JointModel()
                    if prefix == "j":
                        # The history network only needs the shared encoder and xHI head.
                        model.ps = nn.ModuleDict({"enc": model.ps.enc})
                    model.load_state_dict(
                        {k: torch.from_numpy(data[f"{prefix}{i}_{k}"]) for k in model.state_dict()}
                    )
                    models.append(model.eval().to(device))
                setattr(self, f"{prefix}_models", models)
        if self.oof_bin_floor.shape != (272,) or len(self.mask_idx) != 272:
            raise ValueError("Invalid HERA mask or OOF floor")

    def ps_members(self, theta):
        xt = (theta - self.ft_xm) / self.ft_xs
        preds = []
        for m in self.ft_models:
            ps_norm = m(xt)[0].flatten(1)
            logp = torch.clamp(ps_norm * self.ft_ys + self.ft_ym, -2.0, 4.0)
            preds.append(torch.clamp(10.0 ** logp[:, self.mask_idx] - self.ft_floor, min=0.0))
        return torch.stack(preds, dim=1)

    def history_tensor(self, theta):
        xj = (theta - self.j_xm) / self.j_xs
        return torch.median(
            torch.stack([jm.xhi(jm.ps.enc(xj)) * self.j_hs + self.j_hm for jm in self.j_models]),
            dim=0,
        ).values.clamp(0, 1)

    def power_mean(self, members):
        """Project the mean only. The legacy member scatter is diagnostic."""
        ps = members.mean(1)
        return ps if self.chunk_pair is None else self.chunk_pair.apply(ps, "nearest")

    @torch.inference_mode()
    def predict_ps_and_sig(self, th10):
        batch = PLBatch(th10, self.pl_width)
        xt = torch.as_tensor(batch.x, dtype=torch.float32, device=self.device)
        arr = batch.project(self.ps_members(xt).cpu().numpy().astype(float), 0)
        return self.power_mean(arr), np.hypot(self.gamma_ft * arr.std(1), self.oof_bin_floor[None, :])

    @torch.inference_mode()
    def predict_history(self, th10):
        batch = PLBatch(th10, self.pl_width)
        xt = torch.as_tensor(batch.x, dtype=torch.float32, device=self.device)
        return batch.project(self.history_tensor(xt).cpu().numpy(), 0, 1)

    def predict_tau_and_xhi59(self, th10, z32):
        xhi_all = self.predict_history(th10)
        tau = optical_depth(xhi_all, z32)
        iz59 = int(np.argmin(np.abs(z32 - 5.9)))
        return tau, xhi_all[:, iz59]


def optical_depth(xhi_all, z32):
    OMm, OMb, h, Yp = 0.308, 0.0484, 0.678, 0.245
    OMl = 1.0 - OMm
    H0 = 100.0 * h / 3.085677581491367e19
    sigma_T = 6.6524587321e-25
    mp_g = 1.67262192369e-24
    G = 6.67430e-8
    rho_c = 3.0 * H0 * H0 / (8.0 * np.pi * G)
    nH0 = (1.0 - Yp) * OMb * rho_c / mp_g
    fHe = Yp / (4.0 * (1.0 - Yp))
    z_full = np.concatenate([[0.0], z32, [35.0]])
    xe = np.concatenate(
        [
            np.ones((len(xhi_all), 1), dtype=float) * (1.0 + fHe),
            (1.0 - xhi_all) * (1.0 + np.where(z32[None, :] < 3.0, 2.0 * fHe, fHe)),
            np.zeros((len(xhi_all), 1), dtype=float),
        ],
        axis=1,
    )
    c_cgs = 2.99792458e10
    integrand = xe * ((1.0 + z_full) ** 2 / np.sqrt(OMm * (1.0 + z_full) ** 3 + OMl))[None, :]
    tau = (sigma_T * nH0 * c_cgs / H0) * (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(
        integrand, z_full, axis=1
    )
    return tau


def gaussian_terms(pred, data, sigma, floor, *, variance_reference=None):
    """Quadratic and normalization separately. Use shared variance only for diagnosis."""
    amplitude = pred if variance_reference is None else variance_reference
    var = np.square(sigma) + np.square(0.20 * amplitude) + np.square(floor)
    if np.any(var <= 0) or not np.isfinite(var).all():
        raise ValueError("Nonpositive or nonfinite variance")
    return (
        -0.5 * np.sum(np.square(pred - data) / var, axis=-1),
        -0.5 * np.sum(np.log(2 * np.pi * var), axis=-1),
    )


class Likelihood:
    def __init__(self, root=INPUTS, device="cpu", *, pl_width=WIDTH, consistent_chunks=False):
        self.model = Surrogate(root, device, pl_width=pl_width, consistent_chunks=consistent_chunks)
        self.ref = self.model.ref
        self.park = PLUVLF(root / "uvlf_10d_table.npz", pl_width)
        self.jwst = PLUVLF(root / "uvlf_10d_hst_jwst34_table.npz", pl_width)

    def components(self, theta, *, benchmark=None, mock=None):
        """Real 34-point D0 by default. Benchmark selects historical LF27 and synthetic tau."""
        x = np.atleast_2d(np.asarray(theta, dtype=float))
        r = self.ref
        if x.shape[1] != 10 or not np.isfinite(x).all() or np.any((x < r["lo"]) | (x > r["hi"])):
            raise ValueError("Point outside production support")
        if benchmark is not None and mock is not None:
            raise ValueError("Cannot mix conditional recovery and observed-data designs")
        tau, xhi = self.model.predict_tau_and_xhi59(x, r["z32"])
        if benchmark is None:
            lf = self.jwst
            center = 0.0544
            width = np.where(tau < center, 0.0081, 0.007)
        else:
            lf = self.park
            center = float(r["tau_" + benchmark])
            width = 0.007
            mock = r["ref_" + benchmark]
        out = dict(
            tau=tau,
            xhi59=xhi,
            lf=lf.loglike_batch(x),
            tau_term=-0.5 * np.square((tau - center) / width),
            xhi_term=-0.5 * np.square(np.maximum(xhi - 0.06, 0) / 0.05),
        )
        out["total"] = out["lf"] + out["tau_term"] + out["xhi_term"]
        if mock is not None:
            if np.shape(mock) != (272,) or not np.isfinite(mock).all():
                raise ValueError("Expected one finite 272-bin mock")
            ps, _ = self.model.predict_ps_and_sig(x)
            quad, norm = gaussian_terms(ps, mock, r["sigma_obs"], self.model.oof_bin_floor)
            out.update(quadratic=quad, log_normalization=norm, total=out["total"] + quad + norm)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--benchmark", choices=("pl", "bt10", "bt3", "observed"), default="pl")
    parser.add_argument("--theta", type=float, nargs=10)
    parser.add_argument("--legacy-v4", action="store_true", help="Replay without the PL correction")
    parser.add_argument(
        "--consistent-chunks",
        action="store_true",
        help="Experimental projection at common k in the z=5.9 and 6 rows",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    # The input directory can be moved, but the production model must match its release.
    hashes = json.loads((PAPER / "artifacts.json").read_text())["inputs"]
    names = ("v4_inference.npz", "ref_bundle_v3.npz", "uvlf_10d_table.npz", "uvlf_10d_hst_jwst34_table.npz")
    if args.consistent_chunks:
        names += ("native_sources.json",)
    checked(args.inputs, {name: hashes[name] for name in names})
    like = Likelihood(
        args.inputs, pl_width=0 if args.legacy_v4 else WIDTH, consistent_chunks=args.consistent_chunks
    )
    tag = None if args.benchmark == "observed" else args.benchmark
    point = args.theta or like.ref["truth_" + (tag or "pl")].tolist()
    result = like.components(point, benchmark=tag)
    print(
        json.dumps(
            dict(
                design=args.benchmark,
                consistent_chunks=args.consistent_chunks,
                pl_width=like.model.pl_width,
                theta=point,
                **{k: float(v[0]) for k, v in result.items()},
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
