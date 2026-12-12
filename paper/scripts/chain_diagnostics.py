"""Diagnostics on ordered (retained step, independent ensemble, interacting walker) arrays."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from compute_10d_dual_prior import NS_PL, PARAM_NAMES

RHAT_LIMIT = 1.01
LOG_BF_MCSE_TARGET = 0.2
BATCHES = 24


def rank_normal(x):
    return ndtri((rankdata(x).reshape(x.shape) - 0.375) / (x.size + 0.25))


def split_rhat(x):
    """As in the production diagnostic, use the two time series of ensemble means."""
    n = len(x) // 2
    if n < 2 or x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Need ordered finite ensemble histories")
    split = np.column_stack((x[:n], x[-n:]))

    def basic(values):
        z = rank_normal(values)
        within = z.var(axis=0, ddof=1).mean()
        if within <= 0:
            raise ValueError("Degenerate ensemble trace")
        return float(np.sqrt((n - 1) / n + z.mean(axis=0).var(ddof=1) / within))

    return basic(split), basic(abs(split - np.median(split)))


def ess(x):
    """Autocorrelation of ensemble averages via initial monotone positive pairs.

    ESS compares variance of the mean to an iid sample of individual draws.
    Each time series already averages over all interacting walkers.
    """
    a = x.mean(axis=2)
    a -= a.mean(axis=0)
    n = len(a)
    ft = np.fft.rfft(a, n=2 * n, axis=0)
    ac = np.fft.irfft(abs(ft) ** 2, n=2 * n, axis=0)[:n].mean(axis=1) / n
    if ac[0] <= 0:
        return None, None
    pairs = np.minimum.accumulate(ac[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1) / ac[0])
    iat = max(1.0, 2 * pairs[pairs > 0].sum() - 1.0)
    return round(float(x.var() * a.size / (ac[0] * iat)), 1), round(float(iat), 2)


def batch_error(x):
    """Nonoverlapping batch means, including all walkers in each time block."""
    n, runs, walkers = x.shape
    if n % BATCHES:
        raise ValueError("Incomplete batches")
    means = x.reshape(BATCHES, n // BATCHES, runs, walkers).mean(axis=(1, 3))
    return float(np.sqrt(means.var(axis=0, ddof=1).sum() / BATCHES) / runs)


def prior_errors(samples, w):
    ms = samples[..., 9]
    w = w / w.mean()
    p = float(np.mean(w * (ms > NS_PL)))
    measured = all(np.any(v <= NS_PL) and np.any(v > NS_PL) for v in ms.transpose(1, 0, 2))
    se = batch_error(w * ((ms > NS_PL) - p)) if measured else None
    log_se = se / (p * (1 - p)) if measured else None
    quantiles = {}
    for i, name in enumerate(PARAM_NAMES):
        values = samples[..., i]
        order = np.argsort(values, axis=None)
        xs = values.ravel()[order]
        cdf = np.cumsum(w.ravel()[order])
        cdf /= cdf[-1]
        errors = []
        for q in (0.025, 0.16, 0.5, 0.84, 0.975):
            cutoff = np.interp(q, cdf, xs)
            dp = batch_error(w * ((values <= cutoff) - q))
            lo, hi = np.interp([q - dp, q + dp], cdf, xs)
            errors.append(float((hi - lo) / 2))
        quantiles[name] = errors
    return dict(
        blue_mcse=se,
        log_interval_bf_mcse=log_se,
        p_blue_by_ensemble=[
            float(np.average(ms[:, j] > NS_PL, weights=w[:, j])) for j in range(ms.shape[1])
        ],
        quantile_probabilities=[0.025, 0.16, 0.5, 0.84, 0.975],
        tail_precision_pass=log_se is not None and log_se <= LOG_BF_MCSE_TARGET,
        nonblue_by_ensemble=(ms <= NS_PL).sum(axis=(0, 2)).tolist(),
        quantile_mcse=quantiles,
    )


def diagnostics(path, bounds):
    with np.load(path) as data:
        burn, thin, steps = (int(data[k]) for k in ("burnin", "thin", "step"))
        raw = data["chain"]
    if (
        thin <= 0
        or burn % thin
        or steps != len(raw) * thin
        or raw.ndim != 4
        or raw.shape[1:] != (2, 64, 10)
        or not 0 <= burn < steps
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Invalid, flattened or unordered production chain")
    samples = raw[burn // thin :]
    lo, hi = bounds
    if np.any((samples < lo) | (samples > hi)):
        raise ValueError("Draw outside the declared prior")
    details = {}
    for i, name in enumerate(PARAM_NAMES):
        v = samples[..., i]
        z, folded = split_rhat(v.mean(axis=2))
        bulk, iat = ess(rank_normal(v))
        tails = [ess((v <= q).astype(float))[0] for q in np.quantile(v, [0.05, 0.95])]
        if name == "KP_h_Mpc":
            width = 0.01 * np.log(hi[i] / lo[i])
            left, right = lo[i] * np.exp(width), hi[i] * np.exp(-width)
        else:
            edge = 0.01 * (hi[i] - lo[i])
            left, right = lo[i] + edge, hi[i] - edge
        details[name] = dict(
            rank_rhat=z,
            folded_rhat=folded,
            bulk_ess=bulk,
            tail_ess=min(tails) if all(tails) else None,
            iat_saved_steps=iat,
            near_limits=[float((v < left).mean()), float((v > right).mean())],
        )
    return dict(
        shape=list(raw.shape),
        burnin=burn,
        thin=thin,
        steps=steps,
        max_Rhat=max(max(d["rank_rhat"], d["folded_rhat"]) for d in details.values()),
        params=details,
        batches_per_ensemble=BATCHES,
        target_log_bf_mcse=LOG_BF_MCSE_TARGET,
        log_uniform_kp_native=prior_errors(samples, np.ones(samples.shape[:-1])),
        uniform_kp_reweighted=prior_errors(samples, samples[..., 8]),
    )


def convergence(report, recomputed):
    keys = (
        "convergence_established",
        "max_Rhat",
        "min_len_over_ensemble_iat",
        "min_len_over_walker_iat",
        "bootstrapped",
        "warmup_acc",
        "acc",
        "likelihood_mode",
    )
    result = {k: report.get(k) for k in keys}

    def valid(k, limit):
        v = result[k]
        return isinstance(v, (int, float)) and np.isfinite(v) and v > limit

    rhat = recomputed.get("max_Rhat")
    passed = (
        result["convergence_established"] is True
        and valid("max_Rhat", 0)
        and result["likelihood_mode"] == "normalized_v4_plinv_oof_bin_floor"
        and result["max_Rhat"] <= RHAT_LIMIT
        and valid("min_len_over_ensemble_iat", 50)
        and valid("min_len_over_walker_iat", 50)
        and isinstance(rhat, (int, float))
        and 0 < rhat <= RHAT_LIMIT
    )
    result["chain_gate_pass"] = bool(passed)
    result["tail_precision_pass"] = all(
        recomputed.get(k, {}).get("tail_precision_pass") is True
        for k in ("log_uniform_kp_native", "uniform_kp_reweighted")
    )
    result["status"] = "provisional"  # Native tail calibration is a separate gate.
    return result
