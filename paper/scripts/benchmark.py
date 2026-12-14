"""PL-side fixed-template separation. No nuisance fit or emulator floor in this statistic."""
import json
import numpy as np

from products import INPUTS, OUTPUT, QA, sha, write_json


def production(root=INPUTS):
    with np.load(root / "ref_bundle_v3.npz") as r:
        mask = r["mask_1024"]
        return dict(
            z_272=np.repeat(r["z32"], 32)[mask],
            k_272=np.tile(r["k32"], 32)[mask],
            sigma_hera=r["sigma_obs"],
            ref_pl=r["ref_pl"],
            ref_bt10=r["ref_bt10"],
            ref_bt3=r["ref_bt3"],
        )


def separation(data):
    z, k, sigma, pl, b10, b3 = [
        np.asarray(data[name]) for name in ("z_272", "k_272", "sigma_hera", "ref_pl", "ref_bt10", "ref_bt3")
    ]
    if (
        any(x.shape != (272,) or not np.isfinite(x).all() for x in (z, k, sigma, pl, b10, b3))
        or np.any(sigma <= 0)
        or len(set(zip(z, k))) != 272
    ):
        raise ValueError("Invalid or duplicate bandpowers")
    slice10 = z == 10
    single = slice10 & np.isclose(k, 0.24384, atol=1e-5)
    if single.sum() != 1 or slice10.sum() != 24:
        raise ValueError("Unexpected z=10 selection")
    err = np.hypot(sigma, 0.2 * pl)
    return {
        name: dict(
            n=int(mask.sum()),
            k_Mpc_inv=k[mask].tolist(),
            bt10=float(np.linalg.norm(((b10 - pl) / err)[mask])),
            bt3=float(np.linalg.norm(((b3 - pl) / err)[mask])),
        )
        for name, mask in [("single", single), ("slice", slice10), ("all", np.ones(272, bool))]
    }


def report():
    legacy = QA / "hera272_benchmark_ps.json"
    return dict(
        statistic="sqrt(sum((BT-PL)^2 / (sigma_obs^2 + (0.2 PL)^2)))",
        legacy_sha256=sha(legacy),
        production_sha256=sha(INPUTS / "ref_bundle_v3.npz"),
        legacy=separation(json.loads(legacy.read_text())),
        production=separation(production()),
    )


if __name__ == "__main__":
    write_json(OUTPUT / "qa/template_separation.json", report())
