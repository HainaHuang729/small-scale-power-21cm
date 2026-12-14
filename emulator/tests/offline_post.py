"""Frozen non21_likelihood kernels for adapter tests. No simulation or data loader.

Functions copied verbatim from the non21_likelihood.py identified by
contracts/fixed/science_contract.json (e60f43ea70bc1fc5d274c7645b9a0928c41f3785d3be0546e8f1cc18af4145fa).
"""
from __future__ import annotations

import os
import sys
from typing import Callable, Sequence
from unittest.mock import patch

import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline

Array = np.ndarray


def build_adapter(cls, *args, **kwargs):
    if os.environ.get("BT_NATIVE_TESTS") == "1":
        return cls(*args, **kwargs)
    name = "workflows.MCMC.fixed_btps_posterior.inference.non21_likelihood"
    with patch.object(sys, "path", list(sys.path)), patch.dict(sys.modules, {name: sys.modules[__name__]}):
        return cls(*args, verify=False, **kwargs)


def _as_finite_1d(values: Sequence[float] | Array, name: str) -> Array:
    result = np.asarray(values, dtype=float)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {result.shape}")
    if result.size == 0 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values")
    return result


def prepare_history(
    redshifts: Sequence[float] | Array,
    values: Sequence[float] | Array,
) -> tuple[Array, Array]:
    """Return an increasing redshift grid with values reordered by one paired argsort."""

    z = _as_finite_1d(redshifts, "redshifts")
    history = np.asarray(values, dtype=float)
    if history.ndim not in (1, 2):
        raise ValueError(f"history must be one- or two-dimensional, got {history.shape}")
    if history.shape[-1] != z.size:
        raise ValueError("The last history dimension must match the redshift grid")
    if not np.all(np.isfinite(history)):
        raise ValueError("history must contain finite values")

    order = np.argsort(z)
    ordered_z = z[order]
    if np.any(np.diff(ordered_z) <= 0):
        raise ValueError("Redshift nodes must be unique")
    return ordered_z, history[..., order]


def loglike_neutral_fraction(
    redshifts: Sequence[float] | Array,
    xhi: Sequence[float] | Array,
    *,
    target_redshift: float = 5.9,
    threshold: float = 0.06,
    sigma: float = 0.05,
    model_error: float | Sequence[float] | Array = 0.0,
) -> float | Array:
    """Evaluate the one-sided McGreer likelihood with linear extrapolation."""

    z, history = prepare_history(redshifts, xhi)
    rows = np.atleast_2d(history)
    prediction = np.array(
        [InterpolatedUnivariateSpline(z, row, k=1)(target_redshift) for row in rows],
        dtype=float,
    )
    prediction = np.clip(prediction, 0.0, 1.0)

    error = np.asarray(model_error, dtype=float)
    if error.ndim == 0:
        error_at_target = np.full(rows.shape[0], float(error))
    else:
        if error.shape[-1] != z.size:
            raise ValueError("model_error history must match the redshift grid")
        _, ordered_error = prepare_history(redshifts, error)
        error_rows = np.atleast_2d(ordered_error)
        if error_rows.shape[0] not in (1, rows.shape[0]):
            raise ValueError("model_error batch size must be one or match xhi")
        if error_rows.shape[0] == 1 and rows.shape[0] > 1:
            error_rows = np.repeat(error_rows, rows.shape[0], axis=0)
        error_at_target = np.array(
            [InterpolatedUnivariateSpline(z, row, k=1)(target_redshift) for row in error_rows]
        )

    total_sigma = np.sqrt(float(sigma) ** 2 + np.square(error_at_target))
    result = np.where(
        prediction > float(threshold),
        -0.5 * np.square((float(threshold) - prediction) / total_sigma),
        0.0,
    )
    return float(result[0]) if history.ndim == 1 else result


def loglike_split_normal_tau(
    tau: float | Sequence[float] | Array,
    *,
    tau_error: float | Sequence[float] | Array = 0.0,
    mean: float,
    sigma_upper: float,
    sigma_lower: float,
) -> float | Array:
    """Evaluate a numerically valid split-normal optical-depth likelihood.

    The upper observational error applies above the central value and the
    lower error below it. Conditional-mean emulator RMSE is added in
    quadrature. Unlike the legacy asymmetric interpolation, the result cannot
    become positive far from the measured value.
    """

    tau_value = np.asarray(tau, dtype=float)
    tau_err = np.asarray(tau_error, dtype=float)
    if not np.all(np.isfinite(tau_value)) or not np.all(np.isfinite(tau_err)):
        raise ValueError("tau and tau_error must be finite")
    if sigma_upper <= 0.0 or sigma_lower <= 0.0 or np.any(tau_err < 0.0):
        raise ValueError("optical-depth uncertainties must be non-negative")
    observational_sigma = np.where(
        tau_value >= float(mean), float(sigma_upper), float(sigma_lower)
    )
    total_sigma = np.sqrt(np.square(observational_sigma) + np.square(tau_err))
    result = -0.5 * np.square((tau_value - float(mean)) / total_sigma)
    if np.any(result > 0.0) or not np.all(np.isfinite(result)):
        raise FloatingPointError("split-normal tau likelihood invariant failed")
    return float(result) if result.ndim == 0 else result


def tau_from_history(
    redshifts: Sequence[float] | Array,
    xhi: Sequence[float] | Array,
    *,
    user_params: object,
    cosmo_params: object,
    compute_tau_fn: Callable[..., float] | None = None,
    z_min: float = 5.0,
    z_max: float = 30.0,
    interpolation_points: int = 25,
) -> float:
    """Reduce one xHI history with the repository's frozen 25-node tau semantics."""

    z, history = prepare_history(redshifts, xhi)
    if history.ndim != 1:
        raise ValueError("tau_from_history accepts one history at a time")
    if interpolation_points < 3:
        raise ValueError("At least three tau interpolation points are required")
    target_z = np.linspace(float(z_min), float(z_max), int(interpolation_points))
    target_xhi = InterpolatedUnivariateSpline(z, history, k=1)(target_z)
    target_xhi = np.clip(target_xhi, 0.0, 1.0)
    if compute_tau_fn is None:
        from py21cmfast import compute_tau as compute_tau_fn

    return float(
        compute_tau_fn(
            user_params=user_params,
            cosmo_params=cosmo_params,
            redshifts=target_z,
            global_xHI=target_xhi,
        )
    )
