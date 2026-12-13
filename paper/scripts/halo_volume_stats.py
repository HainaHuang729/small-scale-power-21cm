"""Keep size, particle number and input-cutoff contrasts separate."""
from itertools import chain
import numpy as np

from halo_plan import SEEDS, SHAPES
from halo_volume_plan import CUTOFFS, LARGE_GRIDS


def contrasts():
    """Each arm has (side, particles per axis, cutoff). Change one control at a time."""
    for cut in CUTOFFS:
        yield f"volume_{cut}", (4, 192, cut), (8, 384, cut)
    for side, grids in [(4, (192, 256)), (8, LARGE_GRIDS)]:
        cuts = CUTOFFS if side == 4 else CUTOFFS[1:]
        for k in cuts:
            yield f"resolution_{side}_{k}", (side, grids[0], k), (side, grids[1], k)
        for n in grids:
            for k in (40, 80):
                if (side, n, k) == (8, 432, 40):
                    continue
                yield f"cutoff_{n}_{k}", (side, n, k), (side, n, k + 40)


def changes(first, second):
    """Fractional comparisons are undefined if a tracer or its reference is nonpositive."""
    if any(v is None or not np.isfinite(v) or v <= 0 for v in chain(first, second)):
        return None
    pl, bt = [y / x for x, y in zip(first, second, strict=True)]
    return dict(PL=pl, BT10=bt, enhancement=bt / pl)


def drift(ratios):
    if any(r is None for r in ratios):
        return None
    return max(abs(v - 1) for r in ratios for v in r.values())


def trial(plan, a, b):
    """Check a fixed seed and threshold. The two boxes have PL and BT10 rows."""

    def values(pair, key, mesh="fine"):
        if key in ("low", "mid", "common"):
            return [pair[shape][mesh][key]["bias"] for shape in SHAPES]
        return [pair[shape][key] for shape in SHAPES]

    resolved = all(
        row["particles_at_cut"] >= plan["min_particles"] and row["halos"] >= plan["min_halos"]
        for row in chain(a.values(), b.values())
    )
    ratios = {key: changes(values(a, key), values(b, key)) for key in ("per_mpc3", "fcoll", "cell_slope")}
    mesh = {}
    for key in ("low", "mid", "common"):
        if not all(key in pair["PL"].get("fine", {}) for pair in (a, b)):
            continue
        ratios[key] = changes(values(a, key), values(b, key))
        # Sensitivity to assignment when replacing the baseline by cells twice as wide.
        mesh[key] = [changes(values(pair, key), values(pair, key, "coarse")) for pair in (a, b)]
    return dict(resolved=resolved, ratios=ratios, mesh=mesh)


def assess(plan, trials):
    if [r["seed"] for r in trials] != list(SEEDS):
        raise ValueError("Incomplete phase comparisons")
    keys = list(trials[0]["ratios"])
    checks = {"abundance": ("per_mpc3", "fcoll")}
    checks.update({key: (key,) for key in keys})
    result = {}
    for label, group in checks.items():
        deltas = [r["ratios"][q] for r in trials for q in group]
        mesh = [d for r in trials for d in r["mesh"].get(label, [])]
        limit = plan["tolerance"] + 1e-12
        worst = drift(deltas)
        mesh_change = drift(mesh) if mesh else None
        if not all(r["resolved"] for r in trials):
            status = "sparse"
        elif worst is None:
            status = "unresolved"
        elif mesh and (mesh_change is None or mesh_change > limit):
            status = "mesh"
        else:
            status = "pass" if worst <= limit else "fail"
        result[label] = dict(decision=status, max_change=worst, mesh_change=mesh_change)
    return result


def mass_contributions(first, second):
    """Resolve the change in cumulative mass into additive, disjoint mass intervals."""
    if [v["mass"] for v in first] != [v["mass"] for v in second]:
        raise ValueError("Mass intervals do not coincide")

    def disjoint(rows):
        f = [v["fcoll"] for v in rows]
        bins = -np.diff(f + [0.0])
        if (bins < 0).any() or not np.isfinite(bins).all():
            raise ValueError("Invalid cumulative mass fractions")
        return bins

    x, y = disjoint(first), disjoint(second)
    change = y - x
    denominator = first[0]["fcoll"]
    return dict(
        first=x.tolist(),
        second=y.tolist(),
        delta=change.tolist(),
        relative=(change / denominator).tolist() if denominator else None,
    )


def compare(plan, records):
    """Index by physical settings so a run can enter more than one contrast."""
    indexed = {}
    for case, record in records:
        k = (case.get("side", 4), case["grid"], case["cutoff"], case["seed"], case["shape"])
        if k in indexed:
            raise ValueError("Duplicate halo run")
        indexed[k] = record
    results = []
    for z in plan["redshifts"]:
        for i, m in enumerate(plan["thresholds_msun"]):

            def select(arm, seed):
                rows = {s: indexed[(*arm, seed, s)][f"z{z:g}"][i] for s in SHAPES}
                if any(row["mass"] != m for row in rows.values()):
                    raise ValueError("Different mass thresholds")
                return rows

            comparisons = {}
            for label, start, end in contrasts():
                trials = [
                    dict(seed=seed, **trial(plan, select(start, seed), select(end, seed))) for seed in SEEDS
                ]
                comparisons[label] = dict(start=start, end=end, checks=assess(plan, trials), trials=trials)
            results.append(dict(z=z, mass=m, comparisons=comparisons))
    decomposition = []
    for z in plan["redshifts"]:
        for cut in CUTOFFS:
            for seed in SEEDS:
                for shape in SHAPES:
                    a, b = [indexed[(side, 48 * side, cut, seed, shape)][f"z{z:g}"] for side in (4, 8)]
                    decomposition.append(
                        dict(z=z, cutoff=cut, seed=seed, shape=shape, **mass_contributions(a, b))
                    )
    return dict(
        thresholds=results, mass_edges=plan["thresholds_msun"], volume_mass_contributions=decomposition
    )
