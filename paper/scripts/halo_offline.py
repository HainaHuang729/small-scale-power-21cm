"""Use the gravityCU periodic slab finder after releasing the evolution GPU buffers."""
import ctypes as ct
import hashlib
from pathlib import Path
import struct

import numpy as np


def membership(ids, groups):
    """Hash the particle partition independently of how equal-size groups are ranked."""
    take = ids != 2147483647
    group = ids[take] - 1
    if np.any((group < 0) | (group >= groups)):
        raise ValueError("Invalid group identifiers")
    first = np.full(groups, len(ids), dtype="<i8")
    np.minimum.at(first, group, np.flatnonzero(take))
    if np.any(first == len(ids)):
        raise ValueError("Missing group")
    canonical = np.full(len(ids), -1, dtype="<i8")
    canonical[take] = first[group]
    return hashlib.sha256(canonical).hexdigest()


def find_groups(library, path, p, c, z):
    with path.open("rb") as f:
        count, box, a = struct.unpack("<Q2d", f.read(24))
    if count != c["grid"] ** 3 or path.stat().st_size < 24 + 24 * count:
        raise ValueError("Truncated particle data or wrong grid")
    np.testing.assert_allclose([box, a], [p["length_hmpc"] / p["h"], 1 / (1 + z)], rtol=1e-7)
    pos = np.memmap(path, mode="r", dtype="<f8", offset=24, shape=(count, 3))
    group_ids = np.empty(count, dtype=np.int64)
    u64 = ct.c_uint64
    groups, members, largest = u64(), u64(), u64()
    fn = ct.CDLL(str(library.resolve())).whole_fof_slabbed
    fn.restype = ct.c_int
    fn.argtypes = (
        [ct.c_void_p, u64]
        + [ct.c_double] * 4
        + [ct.c_int, ct.c_int, ct.c_void_p]
        + [ct.POINTER(u64)] * 3
        + [ct.c_void_p, ct.c_void_p]
    )
    link = p["link_ratio"] * box / c["grid"]
    rc = fn(
        pos.ctypes.data,
        count,
        box,
        box,
        box,
        link,
        p["min_group"],
        p["offline_slabs"],
        group_ids.ctypes.data,
        ct.byref(groups),
        ct.byref(members),
        ct.byref(largest),
        None,
        None,
    )
    if rc or np.count_nonzero(group_ids != 2147483647) != members.value:
        raise RuntimeError(f"Offline FoF failed or returned inconsistent membership ({rc})")
    out = Path(str(path) + ".fof.bin")
    if p.get("check_fof"):
        with out.open("rb") as f:
            n, ng, biggest, minimum, *coords = struct.unpack("<4Q3d", f.read(56))
        if (n, ng, biggest, minimum) != (count, groups.value, largest.value, p["min_group"]):
            raise ValueError("Group counts differ between inline and offline FoF")
        np.testing.assert_allclose(coords, [box, a, link], rtol=1e-12)
        inline = np.memmap(out, mode="r", dtype="<i8", offset=56, shape=(count,))
        hashes = dict(inline=membership(inline, ng), offline=membership(group_ids, ng))
        if hashes["inline"] != hashes["offline"]:
            raise ValueError("Different particle memberships")
        return hashes
    with out.open("xb") as f:
        f.write(struct.pack("<4Q3d", count, groups.value, largest.value, p["min_group"], box, a, link))
        group_ids.tofile(f)
