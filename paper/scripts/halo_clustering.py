"""Finite-band halo-matter cross bias with shared cells for both tracers."""
from functools import lru_cache

import numpy as np

from halo_audit import snapshot


def block_sum(counts, out):
    n = counts.shape[0]
    if counts.shape != (n, n, n) or n % out:
        raise ValueError("Incompatible count meshes")
    return counts.reshape((out, n // out) * 3).sum(axis=(1, 3, 5))


@lru_cache(maxsize=8)
def bands(side, mesh):
    """Signed frequencies. Only the 4/8 pair shares wavevectors in these bands."""
    if side not in (4, 8, 25) or mesh <= side:
        raise ValueError("Invalid side or Nyquist limit")
    m = np.rint(np.fft.fftfreq(mesh) * mesh).astype(int)
    x, y, z = np.meshgrid(m, m, m, indexing="ij", sparse=True)
    q = x * x + y * y + z * z
    mid = (16 * q >= side**2) & (4 * q < side**2)
    result = {"mid": np.flatnonzero(mid)}
    if side >= 8:
        result["low"] = np.flatnonzero((64 * q >= side**2) & (16 * q < side**2))
    if side == 25:
        result["long"] = np.flatnonzero((q > 0) & (64 * q < side**2))
    elif side == 8:
        result["common"] = np.flatnonzero(mid & ((x % 2 == 0) & (y % 2 == 0) & (z % 2 == 0)))
    else:
        result["common"] = result["mid"]
    return result


def cross_bias(matter, halos, side):
    """Ratio of summed real cross to matter auto power. Common FFT factors cancel."""
    if matter.ndim != 3 or len(set(matter.shape)) != 1 or matter.shape != halos.shape:
        raise ValueError("Mismatch between matter and halo grids")
    if np.any(matter < 0) or np.any(halos < 0) or not matter.sum():
        raise ValueError("Bad tracer counts")
    dm = np.fft.fftn(matter / matter.mean() - 1, norm="forward").ravel()
    dh = np.fft.fftn(halos / halos.mean() - 1, norm="forward").ravel() if halos.sum() else None
    result = {}
    for name, indices in bands(side, len(matter)).items():
        m = dm[indices]
        auto = float(np.vdot(m, m).real)
        cross = float(np.vdot(m, dh[indices]).real) if dh is not None else None
        result[name] = dict(
            modes=len(indices),
            mm=auto,
            hm=cross,
            bias=cross / auto if cross is not None and auto > 0 else None,
        )
    return result


def measure(p, c, receipt, values):
    side = p["cells"]
    mesh = p["analysis_mesh"]
    matter = values["matter"]
    indices = values["centers"]
    if (
        matter.shape != (mesh**3,)
        or np.any(matter < 0)
        or indices.shape != (len(values["sizes"]), 3)
        or np.any(indices >= mesh)
        or indices.dtype != np.uint8
        or any(not np.issubdtype(a.dtype, np.integer) for a in values.values())
    ):
        raise ValueError("Bad count or center mesh")
    cube = matter.reshape((mesh,) * 3)
    if not np.array_equal(block_sum(cube, side).ravel(), values["particles"]):
        raise ValueError("Inconsistent matter meshes")
    length = p["length_hmpc"] / p["h"]
    centers = (indices.astype(float) + 0.5) * (length / mesh)
    rows = snapshot(p, c, receipt, dict(values, centers=centers))
    # Sizes are descending. Identical-threshold cuts therefore select the leading rows.
    for row in rows:
        halos = np.zeros_like(cube)
        np.add.at(halos, tuple(indices[: row["halos"]].T), 1)
        if halos.sum() != row["halos"]:
            raise ValueError("Inconsistent number of centers")
        row["fine"] = cross_bias(cube, halos, side)
        row["coarse"] = cross_bias(block_sum(cube, mesh // 2), block_sum(halos, mesh // 2), side)
    return rows
