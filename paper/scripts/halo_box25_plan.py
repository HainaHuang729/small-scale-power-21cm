"""Match particle mass in 8 and 25 h^-1 Mpc boxes and bracket the long-range mesh."""
from halo_plan import SEEDS, SHAPES
from halo_volume_plan import VOLUME, experiment
from products import INPUTS, sha, write_json

PLAN25 = INPUTS / "halo_box25_plan.json"
CHECK = INPUTS / "halo_box25_check.json"


def design25():
    p = experiment()
    del p["pm_per_hmpc"]
    cases = []
    for side, pm, gpus in [(25, 512, 2), (8, 256, 1), (8, 128, 1)]:
        n = side * 30
        for seed in SEEDS:
            for shape in SHAPES:
                cases.append(
                    dict(
                        label=f"L{side}_{shape}_s{seed%100}_n{n}_pm{pm}",
                        side=side,
                        grid=n,
                        pm=pm,
                        gpus=gpus,
                        seed=seed,
                        cutoff=80,
                        shape=shape,
                    )
                )
    return dict(
        p,
        reference=sha(VOLUME),
        cases=cases,
        nested=dict(p["nested"], large_base=640, large_offset=40),
        mesh_per_hmpc=4,
        thresholds_msun=p["thresholds_msun"][1:],
        offline_slabs=16,
    )


def control():
    """Bridge to the earlier PM512 runs and compare both group finders on identical snapshots."""
    p = design25()
    cases = [
        dict(c, label=c["label"].replace("pm256", "pm512"), pm=512)
        for c in p["cases"]
        if c["side"] == 8 and c["pm"] == 256
    ]
    return dict(p, cases=cases, check_fof=True, parent=sha(PLAN25))


if __name__ == "__main__":
    write_json(PLAN25, design25())
    write_json(CHECK, control())
