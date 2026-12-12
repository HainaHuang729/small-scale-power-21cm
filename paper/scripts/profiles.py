"""Audit the archived nuisance fits without assuming a global maximum or Wilks coverage."""
import json
import numpy as np

from products import INPUTS, QA, OUTPUT, sha, write_json

SOURCE = QA / "prd_3tier_attribution_10x10_jwst34.json"
TIERS = ("lf", "lf_reion", "lf_reion_hera272")


def summarize(payload, bounds):
    axes = [(k, m) for m in payload["ms_vals"] for k in payload["kp_vals"]]
    if len(set(axes)) != len(axes):
        raise ValueError("Duplicate axis value")
    out = {}
    for key in TIERS:
        t = payload["tiers"][key]
        rows = {(r["kp"], r["ms"]): r for r in t["grid"]}
        if len(rows) != len(t["grid"]) or set(rows) - set(axes):
            raise ValueError("Duplicate or unregistered grid cell")
        ref = t["lnL_pl_refit"]
        if not np.isfinite(ref):
            raise ValueError("Invalid PL reference")
        cells = []
        for k, m in axes:
            r = rows.get((k, m))
            val = r and r.get("lnL_refit")
            cell = dict(kp=k, ms=m, status="missing" if r is None else "failed")
            if (
                val is not None
                and np.isfinite(val)
                and r.get("fit_success") is not False
                and r.get("converged") is not False
                and r.get("tier") == key
            ):
                hits = []
                for idx, name in zip(t["active_dims"], t["active_names"], strict=True):
                    low, high = bounds[:, idx]
                    if not low <= r[name] <= high:
                        raise ValueError(f"Out of support {key} {k} {m} {name}")
                    if min(r[name] - low, high - r[name]) <= 1e-6:
                        hits.append(name)
                if abs(val - ref - r["delta_lnL_resid_vs_PL"]) > 2e-6:
                    raise ValueError("Inconsistent PL reference")
                cell.update(
                    status="reported" if r.get("converged") else "finite_unverified",
                    nuisance={name: r[name] for name in t["active_names"]},
                    lnL_refit=val,
                    delta_pl=round(val - ref, 6),
                    boundary_hits=hits,
                )
            cells.append(cell)
        valid = [c for c in cells if "lnL_refit" in c]
        if not valid:
            raise ValueError("No finite fits")
        best = max(c["lnL_refit"] for c in valid)
        for c in valid:
            c["delta_grid"] = round(c["lnL_refit"] - best, 6)
        out[key] = dict(
            lnL_pl=ref,
            pl_row_spread=t["pl_row_spread"],
            lnL_grid_max=best,
            max_minus_pl=round(best - ref, 6),
            n_pl=sum(c["delta_pl"] > -2 for c in valid),
            n_grid=sum(c["delta_grid"] > -2 for c in valid),
            n_valid=len(valid),
            n_at_boundary=sum(bool(c["boundary_hits"]) for c in valid),
            active_names=t["active_names"],
            cells=cells,
        )
    return out


def audit():
    payload = json.loads(SOURCE.read_text())
    with np.load(INPUTS / "ref_bundle_v3.npz") as b:
        bounds = np.array([b["lo"], b["hi"]])
    return dict(
        source=SOURCE.name,
        sha256=sha(SOURCE),
        dataset=payload["uvlf_dataset"],
        tau_mock_center=payload["tau_ref_pl"],
        tau_sigma=0.007,
        xhi59_limit=0.06,
        xhi_sigma=0.05,
        units="natural log likelihood",
        threshold="strictly greater than -2",
        hera="PL mock, fixed V=sigma_obs^2+(0.2*ref_pl)^2+OOF^2, quadratic only",
        reference="best archived fit on the ms=0.968 row in each tier",
        optimizer="Differential evolution, neighbor starts and local polishing",
        coordinates="kp in h/Mpc, ms dimensionless. Axis values are nonuniform.",
        fit_dimensions=[4, 6, 8],
        boundary_tolerance=1e-6,
        bounds=bounds.tolist(),
        optimizer_status="No per-cell convergence certificate in the source",
        tiers=summarize(payload, bounds),
    )


if __name__ == "__main__":
    write_json(OUTPUT / "qa/profile_diagnostic.json", audit())
