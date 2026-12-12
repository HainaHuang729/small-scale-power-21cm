"""Local correction for a redundant break at the power-law slope."""
import numpy as np

from fast_uvlf_10d import FastUVLF10D

NS = 0.968
PIVOT = 10.0  # same representative as the two frozen PL injections
WIDTH = 0.0875  # one native UVLF slope spacing, fixed before resampling


class PLBatch:
    """Pack x and the two PL controls needed by each near-PL row.

    Evaluate all three rows with identical preprocessing. Subtract only the
    spurious PL intercept, retaining the model's local response to slope.
    A cubic taper has zero derivative at both the centre and boundary.
    """

    def __init__(self, x, width=WIDTH, pivot=PIVOT):
        if not np.isfinite(width) or width < 0:
            raise ValueError("PL width must be finite and nonnegative")
        self.x = np.atleast_2d(np.asarray(x, dtype=float))
        self.n = len(self.x)
        self.idx = np.empty(0, dtype=int)
        if not width:
            return
        kp, ms = self.x[:, -2:].T
        exact = (ms == NS) | (ms == float(np.float32(NS)))
        if exact.any():
            self.x = self.x.copy()
            self.x[exact, -2:] = pivot, NS
        u = np.abs(ms - NS) / width
        self.idx = np.flatnonzero(~exact & (u < 1) & (kp != pivot))
        if self.idx.size:
            t = u[self.idx]
            self.w = (1 - t) ** 2 * (1 + 2 * t)
            local = self.x[self.idx].copy()
            local[:, -1] = NS
            canonical = local.copy()
            canonical[:, -2] = pivot
            self.x = np.concatenate((self.x, local, canonical))

    def project(self, fields, lower, upper=None):
        """Leading axis is the packed batch. Correct members before pooling."""
        out = fields[: self.n]
        if self.idx.size:
            local, canonical = np.split(fields[self.n :], 2)
            weights = self.w.reshape((-1,) + (1,) * (out.ndim - 1))
            out[self.idx] = np.clip(out[self.idx] + weights * (canonical - local), lower, upper)
        return out


class PLUVLF(FastUVLF10D):
    def __init__(self, path, width=WIDTH):
        super().__init__(path)
        self.width = width

    def _interp_lphi_ref(self, logkp, ms):
        batch = PLBatch(np.column_stack((logkp, ms)), self.width, np.log10(PIVOT))
        values = super()._interp_lphi_ref(*batch.x.T)
        return batch.project(values, -30.0)
