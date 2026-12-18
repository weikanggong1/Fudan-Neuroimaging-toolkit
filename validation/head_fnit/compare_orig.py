"""Independent comparison of completed FNIT_Head_orig and FNIT_Head_fnit TOF visits.

The comparison reads both sessions. No reference image or transform enters FNIT
processing. The shared-transform calculation is a separate diagnostic.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree


COVER, ANGIO, SCORE, VESSEL = (
    "desc-coverage_mask", "angio", "desc-vesselness_map", "desc-vessels_mask"
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path, grid, binary=False):
    img = nib.load(path)
    check(img.shape == grid.shape and np.allclose(img.affine, grid.affine, rtol=0, atol=1e-4),
          f"Grid mismatch in {path.name}")
    data = np.asarray(img.dataobj)
    check(np.isfinite(data).all(), f"Nonfinite values in {path.name}")
    if binary:
        check(not ((data != 0) & (data != 1)).any(), f"Nonbinary mask in {path.name}")
        return data.astype(bool)
    return np.asarray(data, dtype=np.float32)


def identity(root, raw_hash):
    info = read(root / "mra/qc.json")
    check(info.get("status") == "complete", "Incomplete TOF branch")
    expected = info.get("inputs", {}).get("tof", info.get("source_sha256"))
    check(expected == raw_hash, "The TOF input hash does not match the visit")
    manifest = read(root / "mni/mra/manifest.json")
    check(manifest.get("inputs", {}).get("tof", expected) == raw_hash, "Wrong MNI TOF source")
    hashes = {}
    for row in manifest["files"]:
        name = row["label"]
        check(name not in hashes and name in (COVER, ANGIO, SCORE, VESSEL),
              "Unexpected MRA map in manifest")
        file = path_for(root, "MNI", name)
        check(str(file.relative_to(root)) == row["file"] and sha(file) == row["sha256"],
              f"Stale MNI map for {name}")
        hashes[name] = row["sha256"]
    check(len(hashes) == 4, "Missing MNI maps")
    seconds = info.get("seconds", {})
    standard_time = manifest.get("seconds", manifest.get("original_qc", {}).get("seconds"))
    elapsed = info.get("elapsed_seconds")
    if standard_time is None and "map_MNI152" in seconds:
        standard_time = seconds["map_MNI152"]
        elapsed = elapsed - standard_time if elapsed is not None else None
    total = elapsed + standard_time if all(isinstance(t, (int, float))
                                           for t in (elapsed, standard_time)) else None
    return dict(native_and_t1_s=elapsed, mni_s=standard_time, sum_s=total, steps_s=seconds,
                model=info.get("model"), model_sha256=info.get("model_sha256"),
                mni_hashes=hashes, qc_sha256=sha(root / "mra/qc.json"))


def path_for(root, space, label):
    if space == "MNI":
        found = list((root / "mni/mra").glob(f"*_space-MNI152_res-1_{label}.nii.gz"))
        check(len(found) == 1, f"Missing or ambiguous MNI image {label}")
        return found[0]
    prefix = "space-T1w_" if space == "T1w" else ""
    return root / "mra" / f"{prefix}{label}.nii.gz"


def distances(grid, mask, other):
    points = nib.affines.apply_affine(grid.affine, np.argwhere(mask))
    reference = nib.affines.apply_affine(grid.affine, np.argwhere(other))
    if not points.size or not reference.size:
        return None
    values = cKDTree(reference).query(points)[0]
    return dict(p95_mm=float(np.percentile(values, 95)),
                within_1mm=float(np.mean(values <= 1.0 + 1e-6)))


def overlap(a, b, grid=None):
    x, y, z = int(a.sum()), int(b.sum()), int((a & b).sum())
    result = dict(orig=x, fnit=y, both=z, orig_only=x-z, fnit_only=y-z,
                  dice=2*z/(x+y) if x+y else None,
                  jaccard=z/(x+y-z) if x+y else None)
    if grid is not None:
        result["orig_to_fnit"] = distances(grid, a, b)
        result["fnit_to_orig"] = distances(grid, b, a)
    return result


def continuous(a, b, select):
    """Pearson and absolute error. Blocks control memory for high-resolution TOF."""
    n = 0
    sx = sy = x2 = y2 = xy = sae = maximum = 0.0
    for first in range(0, a.shape[-1], 24):
        section = np.s_[..., first:first+24]
        mask = select[section]
        x = a[section][mask].astype(np.float64)
        y = b[section][mask].astype(np.float64)
        if not x.size:
            continue
        n += x.size
        sx += float(x.sum())
        sy += float(y.sum())
        x2 += float(np.sum(x*x))
        y2 += float(np.sum(y*y))
        xy += float(np.sum(x*y))
        difference = np.abs(x-y)
        maximum = max(maximum, float(difference.max()))
        sae += float(difference.sum())
    if n == 0:
        return dict(n=0, r=None, mae=None, max_abs=None, bias=None)
    denom = np.sqrt(max(0., x2-sx*sx/n) * max(0., y2-sy*sy/n))
    r = float(np.clip((xy-sx*sy/n)/denom, -1, 1)) if denom > 0 else None
    return dict(n=n, r=r, mae=sae/n, max_abs=maximum, bias=(sy-sx)/n)


def read_metrics(root, mask, grid):
    with (root / "mra/metrics.csv").open(newline="", encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    metrics = {rec["measurement"]: float(rec["value"]) for rec in records}
    check(len(metrics) == len(records), "Duplicate TOF measurement")
    check(int(mask.sum()) == metrics["vessel_voxels"], "Stale native vessel count")
    volume = mask.sum() * abs(float(np.linalg.det(grid.affine[:3, :3])))
    check(np.isclose(volume, metrics["vessel_mm3"], rtol=1e-5), "Stale native vessel volume")
    return metrics


def fsl_axes(image):
    matrix = np.diag([*image.header.get_zooms()[:3], 1.0])
    if np.linalg.det(image.affine[:3, :3]) > 0:
        matrix[0, 3] = matrix[0, 0] * (image.shape[0]-1)
        matrix[0, 0] *= -1
    return matrix


def shared_lookup(root, standard, coverage, native):
    """Return source indices for the acquired part of the orig MNI grid.

    This is the inverse affine composed with the FSL relative displacement.
    FSL scaled millimetres can have the opposite x-axis from scanner RAS.
    """
    path = root / "mni/transforms/anat/T1_to_MNI_warp.nii.gz"
    image = nib.load(path)
    check(image.shape == (*standard.shape, 3)
          and np.allclose(image.affine, standard.affine, atol=1e-4, rtol=0),
          "Expected the orig MNI 1 mm relative warp")
    mat = np.loadtxt(root / "mra/tof_to_T1.mat")
    check(mat.shape == (4, 4) and np.isfinite(mat).all(), "Invalid TOF matrix")
    inverse = np.linalg.inv(fsl_axes(native)) @ np.linalg.inv(mat)
    warp = np.asarray(image.dataobj)
    check(np.isfinite(warp).all(), "Invalid displacement field")
    voxels = np.argwhere(coverage)
    t1_mm = nib.affines.apply_affine(fsl_axes(standard), voxels) + warp[coverage]
    nearest = np.floor(nib.affines.apply_affine(inverse, t1_mm) + .5).astype(np.int32)
    check(np.all((nearest >= 0) & (nearest < native.shape)), "Invalid acquired field of view")
    return tuple(nearest.T)


def make_shared(array, coverage, lookup):
    result = np.zeros_like(coverage)
    result[coverage] = array[lookup]
    return result


def compare_matrices(orig, test, grid, common):
    """Evaluate inverse rigid differences at matched brain voxel centres."""
    matrices = [np.loadtxt(folder/"mra/tof_to_T1_ras.txt") for folder in (orig, test)]
    for mat in matrices:
        check(mat.shape == (4, 4) and np.isfinite(mat).all()
              and np.isclose(np.linalg.det(mat), 1, atol=.01), "Invalid RAS transform")
    points = nib.affines.apply_affine(grid.affine, np.argwhere(common))
    check(points.size, "Empty common T1 brain")
    a, b = [nib.affines.apply_affine(np.linalg.inv(mat), points) for mat in matrices]
    d = np.linalg.norm(a - b, axis=-1)
    return dict(n=len(d), mean_mm=float(d.mean()), p95_mm=float(np.percentile(d, 95)),
                maximum_mm=float(d.max()))


def evaluate(orig, tested, raw, lookup, ref_coverage, ref_native, ref_mni, keep_panels=False):
    panels = {}
    result = {}
    native_grid = nib.load(path_for(orig, "native", VESSEL))
    check(native_grid.shape == raw.shape
          and np.allclose(native_grid.affine, raw.affine, rtol=0, atol=1e-4), "Raw TOF grid mismatch")
    for space in ("native", "T1w", "MNI"):
        grid = nib.load(path_for(orig, space, VESSEL))
        ca = "desc-brain_mask" if space == "native" else COVER

        def paired(label, binary):
            return [load(path_for(folder, space, label), grid, binary) for folder in (orig, tested)]

        a, b = paired(ca, True)
        common = a & b
        x = ref_native if space == "native" else ref_mni if space == "MNI" else load(
            path_for(orig, space, VESSEL), grid, True)
        y = load(path_for(tested, space, VESSEL), grid, True)
        check(not np.any(x & ~a) and not np.any(y & ~b), "Vessel mask outside its support")
        check(x.any() and y.any(), "Empty vessel candidates")
        note = dict(support=overlap(a, b), candidates=overlap(x, y, grid),
                    candidates_common_support=overlap(x & common, y & common))
        note["orig_outside_test_support"] = int((x & ~b).sum())
        note["fnit_outside_orig_support"] = int((y & ~a).sum())
        u, v = paired(SCORE, False)
        note["score_common_support"] = continuous(u, v, common)
        note["score_vessel_union"] = continuous(u, v, x | y)
        note["score_nonzero_intersection"] = continuous(u, v, (u != 0) & (v != 0))
        del u, v
        if space == "native":
            measured = [read_metrics(p, mask, grid) for p, mask in ((orig, x), (tested, y))]
            note["measures"] = {name: dict(orig=value, fnit=measured[1][name],
                                            delta=measured[1][name]-value)
                                for name, value in measured[0].items() if name in measured[1]}
            if (tested / "mra/vessel_skeleton.nii.gz").exists():
                s, t = paired("vessel_skeleton", True)
                check(not np.any(s & ~x) and not np.any(t & ~y), "Skeleton outside candidate mask")
                note["skeleton"] = overlap(s, t, grid)
                del s, t
            mapped = make_shared(y, ref_coverage, lookup)
            result["shared_MNI"] = overlap(ref_mni, mapped, nib.load(path_for(orig, "MNI", VESSEL)))
            if keep_panels:
                panels["shared"] = mapped
        else:
            u, v = paired(ANGIO, False)
            note["angio_nonzero_intersection"] = continuous(u, v, (u != 0) & (v != 0))
            if space == "T1w":
                brain = load(orig/"anat/T1_mask.nii.gz", grid, True)
                roi = common & brain
                note["rigid_pull"] = compare_matrices(orig, tested, grid, roi)
                note["angio_common_brain"] = continuous(u, v, roi)
            del u, v
        result[space] = note
        if keep_panels:
            panels[space] = (x, y, grid)
        del a, b, common, x, y
    return result, panels


def plot(panels, data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    bg, text, accent = "#081424", "#e8f2fd", "#94cfe8"
    palette = np.array([[4, 11, 19], [255, 165, 60], [19, 206, 213], [222, 232, 243]],
                       dtype=np.uint8)

    def canonical(mask, grid):
        orientation = nib.orientations.io_orientation(grid.affine)
        return nib.orientations.apply_orientation(mask, orientation)

    def paint(ax, p, q, title, aspect):
        # Encode exact overlap before reducing the projection, so two vessels
        # at different depths cannot be drawn as coincident.
        codes = np.any(p & ~q, axis=2).astype(np.uint8)
        only_q = np.any(q & ~p, axis=2)
        both = np.any(p & q, axis=2)
        codes[only_q] = 2
        codes[both] = 3
        ax.imshow(palette[codes.T], interpolation="nearest", origin="lower", aspect=aspect)
        ax.set_axis_off()
        ax.set_title(title, loc="left", color=text, fontsize=11, weight="bold", pad=6)

    fig, axes = plt.subplots(3, 4, figsize=(14.4, 12.9), facecolor=bg)
    fig.subplots_adjust(left=.033, right=.967, top=.877, bottom=.07, wspace=.075, hspace=.30)
    fig.text(.034, .966, "TOF angiography   /   paired vessel candidates",
             color=text, fontsize=19, weight="bold")
    fig.text(.034, .938, "Image left = subject left     ·     Overlap is computed in 3D before projection",
             color=accent, fontsize=11)
    fig.legend(handles=[Patch(facecolor=palette[i]/255, label=name) for i, name in
                        enumerate(["Original only", "FNIT only", "Both"], 1)],
               ncol=3, bbox_to_anchor=(.966, .974), loc="upper right",
               frameon=False, labelcolor=text, fontsize=11)
    pairs = [("native", "Acquired TOF"), ("T1w", "T1w"), ("MNI", "MNI 1 mm"),
             ("shared_MNI", "Shared orig warp")]
    for col, (space, title) in enumerate(pairs):
        a, b, grid = panels["MNI" if space == "shared_MNI" else space]
        if space == "shared_MNI":
            b = panels["shared"]
        a, b = canonical(a, grid), canonical(b, grid)
        spacing = nib.as_closest_canonical(grid).header.get_zooms()[:3]
        note = data[space] if space == "shared_MNI" else data[space]["candidates"]
        ks = np.flatnonzero(a.any(axis=(0, 1)))
        ids = np.quantile(ks, [.29, .65]).astype(int)
        aspect = float(spacing[1]/spacing[0])
        paint(axes[0, col], a, b, f"{title}   {note['dice']:.4f}", aspect)
        for row, index in enumerate(ids, 1):
            width = int(np.floor(3.5/spacing[2]))
            section = np.s_[:, :, max(0, index-width):index+width+1]
            label = f"Slice {index}   /   {(2*width+1)*spacing[2]:.1f} mm slab"
            paint(axes[row, col], a[section], b[section], label, aspect)
    fig.text(.034, .031,
             "Dice reflects agreement with the original workflow. No manual annotation. "
             "Shared projection fixes both rigid and nonlinear transforms.",
             color=accent, fontsize=10.2)
    fig.savefig(path, dpi=146, facecolor=bg, metadata={"Software": "FNIT"})
    plt.close(fig)


def write_csv(results, path):
    def flatten(node, prefix=()):
        for key, value in node.items():
            if isinstance(value, dict):
                yield from flatten(value, (*prefix, key))
            elif isinstance(value, (float, int)) or value is None:
                yield (*prefix, key), value
    previous = dict(flatten(results.get("previous", {})))
    current = dict(flatten(results["current"]))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["space", "measurement", "previous", "current"])
        for key in sorted(current.keys() | previous.keys()):
            writer.writerow([key[0], ".".join(key[1:]), previous.get(key), current.get(key)])


def compare(tof, orig, fnit, out, previous=None):
    raw = nib.load(tof)
    check(raw.ndim == 3, "Expected a 3D acquired TOF")
    raw_hash = sha(tof)
    folders = {"orig": orig, "current": fnit}
    if previous is not None:
        folders["previous"] = previous
    check(all(p.resolve() != out.resolve() and out.resolve() not in p.resolve().parents
              and p.resolve() not in out.resolve().parents for p in folders.values()),
          "Use an independent directory for the comparison")
    results = dict(source_sha256=raw_hash,
                   timings_and_provenance={k: identity(p, raw_hash) for k, p in folders.items()},
                   interpretation="Read-only agreement with an independent workflow. No manual labels.")
    native = nib.load(path_for(orig, "native", VESSEL))
    mni = nib.load(path_for(orig, "MNI", VESSEL))
    covered = load(path_for(orig, "MNI", COVER), mni, True)
    lookup = shared_lookup(orig, mni, covered, native)
    vessels = load(path_for(orig, "native", VESSEL), native, True)
    target = load(path_for(orig, "MNI", VESSEL), mni, True)
    repeated = make_shared(vessels, covered, lookup)
    results["replayed_orig"] = overlap(target, repeated)
    results["replayed_orig"]["mismatch"] = int(np.count_nonzero(repeated != target))
    check(vessels.any() and target.any(), "Empty orig segmentation")
    check(results["replayed_orig"]["dice"] >= .999, "Invalid warp or voxel convention")
    if previous is not None:
        results["previous"], _ = evaluate(orig, previous, raw, lookup, covered, vessels, target)
    results["current"], panels = evaluate(orig, fnit, raw, lookup, covered, vessels, target, True)
    out.mkdir(exist_ok=True, parents=True)
    for name in ("comparison.json", "comparison.csv", "comparison.png"):
        check(not (out/name).exists(), "Use a fresh comparison directory")
    plot(panels, results["current"], out/"comparison.png")
    write_csv(results, out/"comparison.csv")
    (out/"comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(json.dumps({key: {s: values[s]["candidates"]["dice"] for s in ("native", "T1w", "MNI")}
                      | dict(shared_MNI=values["shared_MNI"]["dice"]) for key, values in
                      results.items() if key in ("previous", "current")}, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tof", "orig", "fnit", "previous", "out"):
        parser.add_argument("--"+key, required=key != "previous", type=Path)
    compare(**vars(parser.parse_args()))

