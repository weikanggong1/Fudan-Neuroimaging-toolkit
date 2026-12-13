"""Score one whole-brain BEDPOSTX fit against independent merged FSL maps.

Left = FNIT (or a second FSL seed), right = primary FSL. Bias is left minus
right. Scalar errors include the whole input mask. Angles require two valid
axes and, for each threshold, adequate fractions on both sides. Angular
assignment does not establish that a real tract was recovered.
"""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import nibabel as nib
import numpy as np


THRESHOLDS = (0.05, 0.1, 0.2)


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def describe(x, y):
    diff = x - y
    a = np.abs(diff)
    x0, y0 = x - x.mean(), y - y.mean()
    denom = np.linalg.norm(x0) * np.linalg.norm(y0)
    r = float(np.clip(np.dot(x0, y0) / denom, -1, 1)) if denom and np.ptp(x) and np.ptp(y) else None
    return dict(n=int(x.size), mae=float(a.mean()), rmse=float(np.sqrt(np.mean(diff**2))),
                bias=float(diff.mean()), r=r, p99_abs=float(np.percentile(a, 99)), max_abs=float(a.max()))


def angles(values):
    fields = ("mean_deg", "median_deg", "p95_deg", "p99_deg", "max_deg")
    if not values.size:
        return dict(n=0, **dict.fromkeys(fields))
    summary = [values.mean(), *np.percentile(values, [50, 95, 99]), values.max()]
    return dict(n=int(values.size), **dict(zip(fields, map(float, summary))))


def match(cost, left, right):
    """Maximise cardinality within each voxel, then minimise total axial angle.

    Same-index versus reordered angles use *only* voxels with all k directions
    above threshold on both sides. With missing directions the unmatched counts
    are reported separately. No tie is called a swap.
    """
    n, k = left.shape
    complete = left.all(1) & right.all(1)
    pairs = np.minimum(left.sum(1), right.sum(1))
    best = np.full(n, np.inf)
    chosen = np.zeros(n, dtype=np.int8)
    tied = np.zeros(n, dtype=bool)
    perm = np.array(list(permutations(range(k))))
    indices = np.arange(k)
    for i, order in enumerate(perm):
        valid = left & right[:, order]
        eligible = valid.sum(1) == pairs
        total = (cost[:, indices, order] * valid).sum(1)
        better = eligible & (total < best - 1e-9)
        tied |= eligible & (np.abs(best - total) <= 1e-9)
        tied[better] = False
        chosen[better] = i
        best[better] = total[better]
    order = perm[chosen]
    assigned = left & np.take_along_axis(right, order, axis=1)
    selected = cost[np.arange(n)[:, None], indices, order]
    direct = cost[:, indices, indices]
    if not np.array_equal(assigned.sum(1), pairs):
        raise RuntimeError("incomplete assignment")
    return dict(left_supported=int(left.sum()), right_supported=int(right.sum()),
                pairs=int(pairs.sum()), left_unmatched=int(left.sum()-pairs.sum()),
                right_unmatched=int(right.sum()-pairs.sum()),
                unequal_count_voxels=int((left.sum(1) != right.sum(1)).sum()),
                support_mismatch_voxels=int((left != right).any(1).sum()),
                complete_voxels=int(complete.sum()), ambiguous_voxels=int((complete & tied).sum()),
                swapped_voxels=int((complete & ~tied & (chosen != 0)).sum()),
                same=angles(direct[complete]), matched=angles(selected[complete]),
                all_assigned=angles(selected[assigned]))


def compare(left, right):
    x, a = left
    y, b = right
    k = a.shape[1]
    maps = {key: describe(x[key], y[key]) for key in x}
    fx, fy = (np.column_stack([d[f"f{i+1}"] for i in range(k)]) for d in (x, y))
    valid_x = np.any(a != 0, axis=2)
    valid_y = np.any(b != 0, axis=2)
    dots = np.einsum("vij,vkj->vik", a, b)
    cost = np.degrees(np.arccos(np.clip(np.abs(dots), 0., 1.)))
    axes = {f"f{i+1}": {} for i in range(k)}
    matching = {}
    for threshold in (None, *THRESHOLDS):
        label = "all" if threshold is None else str(threshold)
        supported_x = valid_x if threshold is None else fx >= threshold
        supported_y = valid_y if threshold is None else fy >= threshold
        for i, name in enumerate(axes):
            p, q = supported_x[:, i], supported_y[:, i]
            axes[name][label] = dict(**angles(cost[p & q, i, i]), left_only=int((p & ~q).sum()),
                                     right_only=int((q & ~p).sum()), neither=int((~p & ~q).sum()))
        if threshold is not None and k > 1:
            top2 = match(cost[:, :2, :2], supported_x[:, :2], supported_y[:, :2])
            matching.setdefault("top2", {})[label] = top2
            matching.setdefault("all", {})[label] = top2 if k == 2 else match(cost, supported_x, supported_y)
    return dict(maps=maps, axes=axes, matching=matching)


def reconstruct(theta, phi, mask):
    """Fallback for FSL outputs retaining samples but no dyads. Bound RAM by z slabs."""
    if theta.ndim != 4 or theta.shape != phi.shape or theta.shape[-1] < 1:
        raise ValueError("direction samples need identical 4D grids")
    result = np.zeros(mask.shape + (3,), dtype=np.float64)
    for z in range(0, mask.shape[2], 4):
        slab = np.s_[:, :, z:z+4]
        region = mask[slab]
        if not region.any():
            continue
        t, p = (np.asarray(im.dataobj[slab], dtype=np.float64)[region] for im in (theta, phi))
        if not np.isfinite(t).all() or not np.isfinite(p).all():
            raise ValueError("nonfinite direction samples")
        v = np.stack((np.sin(t)*np.cos(p), np.sin(t)*np.sin(p), np.cos(t)), axis=-1)
        _, axes = np.linalg.eigh(np.einsum("vsi,vsj->vij", v, v))
        result[slab][region] = axes[:, :, -1]
    return result[mask]


def read_outputs(folder, mask, affine, hashes, files, *, audit_fractions=False):
    def image(*stems, optional=False):
        found = [folder/(s+ext) for s in stems for ext in (".nii.gz", ".nii") if (folder/(s+ext)).is_file()]
        if not found and optional:
            return None
        if len(found) != 1:
            raise ValueError(f"expected exactly one NIfTI for {stems} in {folder}")
        path, = found
        stat = path.stat()
        ident = (stat.st_dev, stat.st_ino)
        if ident in files and stems != ("nodif_brain_mask",):
            raise ValueError(f"reused output: {path}")
        files.add(ident)
        hashes[path.name] = digest(path)
        im = nib.load(path)
        if im.shape[:3] != mask.shape or not np.allclose(im.affine, affine, rtol=0, atol=1e-3):
            raise ValueError(f"grid mismatch: {path}")
        return im

    def values(im, tail=()):
        if im.shape != mask.shape + tail:
            raise ValueError(f"unexpected shape: {im.get_filename()}")
        data = np.asarray(im.dataobj)
        if not np.isfinite(data).all() or not np.isrealobj(data):
            raise ValueError(f"invalid values: {im.get_filename()}")
        return data[mask].astype(np.float64)

    own_mask = image("nodif_brain_mask", optional=True)
    if own_mask is not None:
        data = np.asarray(own_mask.dataobj)
        if not np.array_equal(data, mask) or not np.isrealobj(data):
            raise ValueError("output mask differs from input")
    maps = {name: values(image(f"mean_{name}samples")) for name in ("d", "S0")}
    d_std = image("mean_d_stdsamples", optional=True)
    if d_std is not None:
        maps["d_std"] = values(d_std)
    vectors = []
    for i in range(1, 4):
        f = image(f"mean_f{i}samples", optional=i > 1)
        if f is None:
            continue
        if len(vectors) != i - 1:
            raise ValueError("nonconsecutive fibre indices")
        fraction = maps[f"f{i}"] = values(f)
        dyad = image(f"dyads{i}", optional=True)
        if dyad is not None:
            axis = values(dyad, (3,))
        else:
            axis = reconstruct(image(f"merged_th{i}samples", f"th{i}samples"),
                               image(f"merged_ph{i}samples", f"ph{i}samples"), mask)
        norm = np.linalg.norm(axis, axis=1)
        if not np.isfinite(norm).all():
            raise ValueError(f"nonfinite axis norm {i}")
        invalid = norm <= 1e-8
        if (invalid & (fraction >= min(THRESHOLDS))).any():
            raise ValueError(f"zero-length supported axis {i}")
        axis[invalid] = 0
        vectors.append(axis / np.where(invalid, 1., norm)[:, None])
    maps["total_f"] = sum(maps[f"f{i+1}"] for i in range(len(vectors)))
    if any(np.any(a < 0) for a in maps.values()) or (
            not audit_fractions and np.any(maps["total_f"] > 1.00001)):
        raise ValueError("invalid diffusion or fraction map")
    return maps, np.stack(vectors, axis=1)


def score(fnit, fsl, mask, repeat=None, *, audit_native=False):
    fnit, fsl, mask = map(Path, (fnit, fsl, mask))
    img = nib.load(mask)
    data = np.asarray(img.dataobj)
    if (data.ndim != 3 or not np.isrealobj(data) or not np.isin(data, (0, 1)).all()
            or not np.isfinite(img.affine).all() or abs(np.linalg.det(img.affine[:3, :3])) < 1e-8):
        raise ValueError("invalid source mask")
    region = data > 0
    if not region.any():
        raise ValueError("empty mask")
    hashes, files = {"mask": digest(mask)}, set()

    def read(folder, key):
        hashes[key] = {}
        return read_outputs(Path(folder), region, img.affine, hashes[key], files,
                            audit_fractions=audit_native and key in ("fsl", "repeat"))

    reference = read(fsl, "fsl")
    k = reference[1].shape[1]
    model = 2 if "d_std" in reference[0] else 1
    meta = fnit/"run.json"
    if meta.exists():
        run = json.loads(meta.read_text())
        config = run["config"]
        if run.get("nvoxels", int(region.sum())) != int(region.sum()):
            raise ValueError("FNIT voxel count differs from input")
        if config["nfibres"] != k or config["model"] != model:
            raise ValueError("model or fibre count mismatch")
    result = dict(shape=list(region.shape), nvoxels=int(region.sum()), nfibres=k,
                  model=model, sha256=hashes)
    for key, folder in (("fnit", fnit), ("repeat", repeat)):
        if folder is None:
            continue
        target = read(folder, key)
        if target[0].keys() != reference[0].keys():
            raise ValueError("map sets differ")
        row = compare(target, reference)
        if audit_native:
            # Keep the out-of-range native values intact in the primary metrics.
            valid = (target[0]["total_f"] <= 1.00001) & (reference[0]["total_f"] <= 1.00001)
            if not valid.any():
                raise ValueError("No valid fraction sums")
            row["valid_fraction_n"] = int(valid.sum())
            row["valid_fraction_maps"] = {
                k: describe(target[0][k][valid], reference[0][k][valid]) for k in target[0]}
        result[f"{key}_vs_fsl"] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-native", action="store_true",
                        help="Keep FSL mean fraction sums above 1.00001 and also score the valid subset")
    for key in ("fnit", "fsl", "mask", "out", "repeat"):
        parser.add_argument("--"+key, type=Path, required=key != "repeat")
    args = parser.parse_args()
    report = score(args.fnit, args.fsl, args.mask, args.repeat, audit_native=args.audit_native)
    text = json.dumps(report, allow_nan=False, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
