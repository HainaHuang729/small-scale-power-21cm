"""Nonnegative two-chunk interpolation at shared masked wavenumbers."""
import json

import numpy as np
from products import INPUTS

MODES = ("original", "nearest", "raise_lower")


class ChunkPair:
    """Each common k samples the same two nonnegative chunk powers at two redshifts."""

    def __init__(self, r, root=INPUTS):
        z = np.array(json.loads((root / "native_sources.json").read_text())["chunk_redshifts"])
        if z.shape != (12,) or not np.isfinite(z).all() or not np.all(np.diff(z) > 0):
            raise ValueError("Invalid chunk centers")
        target = r["z32"][1:3]
        j = np.searchsorted(z, target)
        if not 0 < j[0] == j[1] < len(z):
            raise ValueError("Targets must share a bracketing interval")
        left, right = z[j[0] - 1 : j[0] + 1]
        a, b = (target - left) / (right - left)
        if not 0 < a < b < 1:
            raise ValueError("Unordered redshifts")
        self.bounds = ((1 - b) / (1 - a), b / a)
        rows, k = np.nonzero(r["mask_1024"].reshape(32, 32))
        self.low = np.isin(rows, [1, 2])
        common = np.intersect1d(k[rows == 1], k[rows == 2])
        self.u = np.flatnonzero((rows == 1) & np.isin(k, common))
        self.v = np.flatnonzero((rows == 2) & np.isin(k, common))
        self.sigma = np.asarray(r["sigma_obs"], dtype=float)
        if (
            not len(common)
            or self.sigma.shape != rows.shape
            or not np.isfinite(self.sigma).all()
            or (self.sigma <= 0).any()
        ):
            raise ValueError("Invalid paired mask or uncertainties")

    def violations(self, p):
        y = p[..., self.u]
        z = p[..., self.v]
        tolerance = 1e-6 * np.maximum(y, z) + 1e-10
        return (z < self.bounds[0] * y - tolerance) | (z > self.bounds[1] * y + tolerance)

    def apply(self, p, method):
        p = np.asarray(p, dtype=float)
        if (
            p.ndim == 0
            or p.shape[-1] != len(self.sigma)
            or (p < 0).any()
            or not np.isfinite(p).all()
            or method not in MODES
        ):
            raise ValueError("Invalid power or correction")
        if method == "original":
            return p.copy()
        out = p.copy()
        y, z = p[..., self.u], p[..., self.v]
        lo, hi = self.bounds
        if method == "raise_lower":
            out[..., self.u] = np.maximum(y, z / hi)
            out[..., self.v] = np.maximum(z, lo * y)
        else:
            a, b = self.sigma[self.u] ** 2, self.sigma[self.v] ** 2
            for m, mask in ((lo, z < lo * y), (hi, z > hi * y)):
                q = (y * b + m * z * a) / (b + m * m * a)
                out[..., self.u] = np.where(mask, q, out[..., self.u])
                out[..., self.v] = np.where(mask, m * q, out[..., self.v])
        return out
