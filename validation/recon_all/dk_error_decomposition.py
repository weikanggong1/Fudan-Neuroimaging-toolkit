"""Offline Desikan–Killiany (DK) error audit for a pair of completed reconstructions.

Run on CPU after both processes exit. All paths are explicit; this program does
not create candidate labels, tune a model or feed references back into FNIT.
"""
import argparse
from collections import Counter
from pathlib import Path
import json

import nibabel as nib
import numpy as np

REGIONS = tuple(i for i in range(1, 36) if i != 4)
LABELS = tuple(base + i for base in (1000, 2000) for i in REGIONS)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_support_bound(reference, common, extra):
    """Maximum macro Dice when all candidate-positive voxels must stay positive.

    Correcting a shared voxel's class improves its target and cannot hurt the old
    class. All shared voxels are therefore correct at optimum. The remaining
    extra voxels are false positives regardless of their labels. For allocation
    x_i >= 0, sum(x_i) = extra, the objective is the mean of the convex functions
    2 common_i / (reference_i + common_i + x_i). A simplex vertex maximizes it,
    even over integers. Trying every class as the sole recipient gives the exact
    upper bound. This allocation need not be anatomically plausible.
    """
    a = np.asarray(reference, dtype=np.float64)
    c = np.asarray(common, dtype=np.float64)
    check(a.ndim == 1 and a.shape == c.shape and len(a) > 0, "Invalid class vectors")
    check(np.all((a > 0) & (c >= 0) & (c <= a)) and extra >= 0,
          "Invalid support counts or absent reference class")
    scores = 2 * c / (a + c)
    return float(scores.mean() - np.min(scores - 2 * c / (a + c + extra)) / len(a))


def confusion(reference, candidate, classes):
    """Class rows are reference, columns are candidate. Index 0 is outside DK."""
    check(reference.shape == candidate.shape, "Incompatible label shapes")
    n = len(classes) + 1
    lut = np.zeros(65536, dtype=np.int32)
    lut[list(classes)] = np.arange(1, n)
    for arr in (reference, candidate):
        check(np.issubdtype(arr.dtype, np.integer) and arr.min() >= 0 and arr.max() < len(lut),
              "Invalid voxel or vertex labels")
    result = np.zeros((n, n), dtype=np.int64)
    for start in range(0, reference.size, 1 << 20):
        part = slice(start, start + (1 << 20))
        flat = lut[reference.flat[part]] * n + lut[candidate.flat[part]]
        result += np.bincount(flat, minlength=n * n).reshape(n, n)
    return result


def decompose(matrix, classes):
    """Partition voxel errors and additive contributions to 1 - macro Dice."""
    matrix = np.asarray(matrix)
    check(matrix.shape == (len(classes) + 1,) * 2 and np.all(matrix >= 0)
          and np.issubdtype(matrix.dtype, np.integer), "Invalid count matrix")
    shared = matrix[1:, 1:]
    a = matrix[1:].sum(1)
    b = matrix[:, 1:].sum(0)
    check(np.all(a > 0), "Missing reference labels, no complete DK macro score")
    tp = shared.diagonal()
    missing = matrix[1:, 0]
    extra = matrix[0, 1:]
    same = shared.sum(1)
    wrong_out = same - tp
    wrong_in = shared.sum(0) - tp
    denom = a + b
    loss = dict(missing=float(np.mean(missing / denom)),
                extra=float(np.mean(extra / denom)),
                wrong_shared=float(np.mean((wrong_out + wrong_in) / denom)))
    macro = float(np.mean(2 * tp / denom))
    check(abs(sum(loss.values()) + macro - 1) < 1e-12, "Incomplete Dice partition")
    rows = []
    for k, label in enumerate(classes):
        rows.append(dict(label=int(label), reference=int(a[k]), candidate=int(b[k]),
                         match=int(tp[k]), missing=int(missing[k]), extra=int(extra[k]),
                         wrong_out=int(wrong_out[k]), wrong_in=int(wrong_in[k]),
                         dice=float(2 * tp[k] / denom[k]), recall=float(tp[k] / a[k]),
                         support_recall=float(same[k] / a[k]),
                         recall_on_shared=float(tp[k] / same[k]) if same[k] else None))
    pairs = [(int(classes[i]), int(classes[j]), int(shared[i, j]))
             for i, j in zip(*np.nonzero(shared)) if i != j]
    pairs.sort(key=lambda x: (-x[2], x[0], x[1]))
    wrong = int(wrong_out.sum())
    overlap = int(shared.sum())
    return dict(reference=int(a.sum()), candidate=int(b.sum()), common=overlap,
                missing=int(missing.sum()), extra=int(extra.sum()), wrong_shared=wrong,
                wrong_hemisphere=sum(n for i, j, n in pairs if i // 1000 != j // 1000),
                shared_error=wrong / overlap if overlap else None,
                support_dice=float(2 * overlap / denom.sum()), macro_dice=macro,
                macro_loss=loss, correct_shared_keep_extra=float(np.mean(2 * same / (a + same + extra))),
                fixed_support_max=fixed_support_bound(a, same, int(extra.sum())),
                correct_support_keep_shared=float(np.mean(2 * (tp + missing) / (a * 2 - wrong_out + wrong_in))),
                regions=rows, confusions=pairs)


def read_map(path, name, like=None):
    img = nib.load(path / "mri" / (name + ".mgz"))
    check(len(img.shape) == 3 and np.isfinite(img.affine).all(), "Invalid image geometry")
    if like is not None:
        check(img.shape == like.shape and np.allclose(img.affine, like.affine, rtol=0, atol=1e-4)
              and np.allclose(img.header.get_vox2ras_tkr(), like.header.get_vox2ras_tkr(), rtol=0, atol=1e-4),
              "Different grids or surface coordinate systems")
    x = np.asanyarray(img.dataobj)
    if not np.issubdtype(x.dtype, np.integer):
        check(np.isfinite(x).all() and np.array_equal(x, np.rint(x)), "Non-integer labels")
    check(x.min() >= 0 and x.max() <= 65535, "Out-of-range labels")
    return img, x.astype(np.uint16, copy=False)


def label_histogram(arr, mask):
    keys, counts = np.unique(arr[mask], return_counts=True)
    return {str(k): int(v) for k, v in zip(keys, counts)}


def boundary_counts(labels, mask, inside, other):
    """Split one-sided DK voxels by the opposite ribbon, keeping exceptions.

    A white or exterior boundary requires ribbon cortex on the DK side.
    Other includes mismatches of cortical support between the two file types.
    """
    ids, source, target = labels[mask], inside[mask], other[mask]
    cortex = (source == 3) | (source == 42)
    white = cortex & ((target == 2) | (target == 41))
    outside = cortex & (target == 0)
    result = {}
    for name, keep in (("white", white), ("outside", outside), ("other", ~(white | outside))):
        hist = np.bincount(ids[keep], minlength=max(LABELS) + 1)
        for label in LABELS:
            result.setdefault(label, {})[name] = int(hist[label])
    return result


def volume(reference, candidate):
    img, a = read_map(reference, "aparc+aseg")
    _, b = read_map(candidate, "aparc+aseg", img)
    result = decompose(confusion(a, b, LABELS), LABELS)
    lut = np.zeros(65536, dtype=bool)
    lut[list(LABELS)] = True
    missing = lut[a] & ~lut[b]
    extra = ~lut[a] & lut[b]
    result["missing_candidate_classes"] = label_histogram(b, missing)
    result["extra_reference_classes"] = label_histogram(a, extra)
    _, r0 = read_map(reference, "ribbon", img)
    _, r1 = read_map(candidate, "ribbon", img)
    u, v = (r0 == 3) | (r0 == 42), (r1 == 3) | (r1 == 42)
    check(u.any() and v.any(), "Ribbon files have no cortical voxels")
    for key, counts in (("missing", boundary_counts(a, missing, r0, r1)),
                        ("extra", boundary_counts(b, extra, r1, r0))):
        for region in result["regions"]:
            split = counts[region["label"]]
            check(sum(split.values()) == region[key], "Ribbon counts disagree with DK volume")
            region[key + "_boundary"] = split
    result["ribbon"] = dict(reference=int(u.sum()), candidate=int(v.sum()),
                            missing=int((u & ~v).sum()), extra=int((v & ~u).sum()),
                            support_dice=float(2 * (u & v).sum() / (u.sum() + v.sum())),
                            missing_with_ribbon_loss=int((missing & u & ~v).sum()),
                            extra_with_ribbon_gain=int((extra & ~u & v).sum()),
                            missing_candidate_classes=label_histogram(r1, missing),
                            extra_reference_classes=label_histogram(r0, extra))
    return result


def surface_inputs(path, hemi):
    """Read one hemisphere; never equate vertex indices across subjects or methods."""
    labels, _, names = nib.freesurfer.read_annot(str(path / "label" / f"{hemi}.aparc.annot"))
    white, first = nib.freesurfer.read_geometry(str(path / "surf" / f"{hemi}.white"))
    sphere, second = nib.freesurfer.read_geometry(str(path / "surf" / f"{hemi}.sphere.reg"))
    check(white.shape == sphere.shape == (labels.size, 3) and np.array_equal(first, second),
          "Sphere and white vertices or faces are not aligned")
    check(np.isfinite(white).all() and np.isfinite(sphere).all(), "Non-finite surface")
    check(np.isin(labels, (-1, 0, 4) + REGIONS).all() and len(names) == 36,
          "Expected standard 36-entry DK annotation")
    norm = np.linalg.norm(sphere, axis=1)
    check(np.all(norm > 0), "Invalid registered sphere")
    return white, sphere / norm[:, None], labels, names


def compare_anchors(source, target, workers=1):
    """Use each labeled source point as the common anchor for two transfers.

    Correspondence W is nearest in white tkReg RAS. Correspondence S is nearest
    in sphere.reg direction. They sample different points on the other mesh.
    Shared disagreement is descriptive, not a causal separation of algorithms.
    """
    from scipy.spatial import cKDTree

    white, sphere, ids, names = source
    other_w, other_s, other_ids, other_names = target
    check(names == other_names, "Mismatched DK annotation table")
    anchors = np.isin(ids, REGIONS)
    x = ids[anchors]
    distance, w = cKDTree(other_w).query(white[anchors], workers=workers)
    chord, s = cKDTree(other_s).query(sphere[anchors], workers=workers)
    y, z = other_ids[w], other_ids[s]
    ok_w, ok_s = np.isin(y, REGIONS), np.isin(z, REGIONS)
    valid = ok_w & ok_s
    match_w, match_s = (y == x), (z == x)
    check(valid.any(), "No common cortical anchors")
    errors_w = valid & ~match_w
    errors_s = valid & ~match_s
    angle = np.degrees(np.arccos(np.clip(np.sum(sphere[anchors] * other_s[w], axis=1), -1, 1)))
    nearest_angle = np.degrees(2 * np.arcsin(np.minimum(chord / 2, 1)))
    def stats(mask):
        return dict(n=int(mask.sum()), white_wrong=int((mask & ~match_w).sum()),
                    sphere_wrong=int((mask & ~match_s).sum()))
    def med(arr, mask=valid):
        return float(np.median(arr[mask])) if mask.any() else None
    return dict(anchors=int(x.size), missing_white=int((~ok_w).sum()),
                missing_sphere=int((~ok_s).sum()), common=stats(valid),
                both_right=int((match_w & match_s).sum()),
                only_white_wrong=int((errors_w & match_s).sum()),
                only_sphere_wrong=int((errors_s & match_w).sum()),
                both_wrong_same=int((errors_w & errors_s & (y == z)).sum()),
                both_wrong_different=int((errors_w & errors_s & (y != z)).sum()),
                white_nn_mm=med(distance), sphere_nn_deg=med(nearest_angle),
                registered_gap_deg_at_white_match=med(angle, match_w & valid),
                registered_gap_deg_at_white_mismatch=med(angle, errors_w),
                strata_deg={name: stats(valid & group) for name, group in
                            [("lt_2", angle < 2), ("2_to_5", (angle >= 2) & (angle < 5)),
                             ("ge_5", angle >= 5)]},
                close_both=stats(valid & (distance <= 0.6) & (nearest_angle <= 0.5)),
                by_region={str(i): stats(valid & (x == i)) for i in REGIONS})


def surfaces(reference, candidate, volumes):
    results = {}
    for hemi, base in (("lh", 1000), ("rh", 2000)):
        a, b = surface_inputs(reference, hemi), surface_inputs(candidate, hemi)
        for region in volumes["regions"]:
            number = region["label"] - base
            if number in REGIONS:
                region["name"] = "ctx-" + hemi + "-" + a[3][number].decode("ascii")
        results[hemi] = {"reference": compare_anchors(a, b), "candidate": compare_anchors(b, a)}
    return results


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def medians(rows):
    from statistics import median

    result = {}
    for k in rows[0]:
        values = [row[k] for row in rows if row[k] is not None]
        result[k] = median(values) if values else None
    return result


def combined_rates(rows):
    n = sum(row["n"] for row in rows)
    return {"n": n, **{key: ratio(sum(row[key] for row in rows), n)
                      for key in ("white_wrong", "sphere_wrong")}}


def surface_rates(sides):
    """Pool the two hemispheres within each subject, one anchor direction at a time."""
    common = combined_rates([s["common"] for s in sides])
    n = common["n"]
    out = dict(common_fraction=n / sum(s["anchors"] for s in sides), **common)
    fields = ("both_right", "only_white_wrong", "only_sphere_wrong",
              "both_wrong_same", "both_wrong_different")
    counts = {k: sum(s[k] for s in sides) for k in fields}
    check(sum(counts.values()) == n, "Anchor count mismatch")
    out.update({k: v / n for k, v in counts.items()})
    out["only_white_among_white_wrong"] = ratio(counts["only_white_wrong"],
                                               sum(s["common"]["white_wrong"] for s in sides))
    for level in ("lt_2", "2_to_5", "ge_5", "close_both"):
        values = [s[level] if level == "close_both" else s["strata_deg"][level] for s in sides]
        out.update({level + "_" + k: v for k, v in combined_rates(values).items()})
    return out


def pooled_region(label, rows, confusions):
    """Count false positives and negatives once each for one DK parcel."""
    parts = ("missing", "extra")
    counts = {part + "_" + key: sum(r[part + "_boundary"][key] for r in rows)
              for part in parts for key in ("white", "outside", "other")}
    for part in parts:
        check(sum(value for key, value in counts.items() if key.startswith(part + "_"))
              == sum(r[part] for r in rows), "Incomplete boundary partition")
    wrong = sum(r["wrong_in"] + r["wrong_out"] for r in rows)
    counts["error_total"] = sum(counts.values()) + wrong
    counts["dk_confused"] = wrong
    others = [k for k in LABELS if k != label]
    totals = {k: confusions[label, k] + confusions[k, label] for k in others}
    check(sum(totals.values()) == wrong, "Confusions disagree with regional totals")
    key = max(others, key=totals.get)
    counts.update(most_confused_id=key if wrong else None,
                  ref_to_neighbor=confusions[label, key], neighbor_to_ref=confusions[key, label])
    return counts


def aggregate(records):
    """Return case summaries and unweighted medians, without source paths or identifiers."""
    check(records, "No paired results")
    surface = ["surfaces" in x for x in records]
    check(all(surface) or not any(surface), "Use the same mode for every subject")
    volumes = [x["volume"] for x in records]
    summaries = []
    for v in volumes:
        check([x["label"] for x in v["regions"]] == list(LABELS), "Inconsistent DK region order")
        check(abs(v["macro_dice"] + sum(v["macro_loss"].values()) - 1) < 1e-12,
              "Dice loss mismatch")
        check(v["macro_dice"] <= v["correct_shared_keep_extra"] + 1e-12
              and v["correct_shared_keep_extra"] <= v["fixed_support_max"] + 1e-12,
              "Fixed-support scores out of order")
        row = {k: v[k] for k in ("reference", "candidate", "common", "missing", "extra",
               "wrong_shared", "wrong_hemisphere", "shared_error", "support_dice", "macro_dice",
               "correct_shared_keep_extra", "fixed_support_max", "correct_support_keep_shared")}
        for k, value in v["macro_loss"].items():
            row["loss_" + k] = value
            row["loss_fraction_" + k] = ratio(value, sum(v["macro_loss"].values()))
        r = v["ribbon"]
        row["ribbon_dice"] = r["support_dice"]
        row["missing_with_ribbon_loss"] = ratio(r["missing_with_ribbon_loss"], v["missing"])
        row["extra_with_ribbon_gain"] = ratio(r["extra_with_ribbon_gain"], v["extra"])
        summaries.append(row)
    result = dict(n=len(records), subjects=summaries, median=medians(summaries), regions=[])
    details = [part + "_boundary" in r for v in volumes for r in v["regions"]
               for part in ("missing", "extra")]
    check(all(details) or not any(details), "Inconsistent boundary detail")
    confusions = Counter()
    if all(details):
        for v in volumes:
            for i, j, n in v["confusions"]:
                confusions[i, j] += n
    for k, label in enumerate(LABELS):
        rows = [v["regions"][k] for v in volumes]
        fields = ("dice", "recall", "support_recall", "recall_on_shared",
                  "reference", "candidate", "match", "missing", "extra", "wrong_in", "wrong_out")
        entry = dict(label=label, **medians([{field: r[field] for field in fields} for r in rows]))
        if all(details):
            entry["pooled"] = pooled_region(label, rows, confusions)
        if all(surface):
            names = {r["name"] for r in rows}
            check(len(names) == 1, "Annotation name mismatch")
            entry["name"] = rows[0]["name"]
            side = "lh" if label < 2000 else "rh"
            for direction in ("reference", "candidate"):
                rates = [combined_rates([rec["surfaces"][side][direction]["by_region"][str(label % 1000)]])
                         for rec in records]
                entry[direction + "_anchors"] = medians(rates)
        result["regions"].append(entry)
    if all(surface):
        result["surfaces"] = {}
        for direction in ("reference", "candidate"):
            values = [surface_rates([rec["surfaces"][h][direction] for h in ("lh", "rh")])
                      for rec in records]
            result["surfaces"][direction] = {"subjects": values, "median": medians(values)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Completed reference subject directory")
    parser.add_argument("--candidate", type=Path, help="Independent FNIT subject directory")
    parser.add_argument("--aggregate", nargs="+", type=Path,
                        help="Summarize one offline result JSON per distinct subject, in input order")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file outside both subjects")
    parser.add_argument("--surfaces", action="store_true",
                        help="Compare DK annotations at white and sphere.reg nearest neighbors")
    args = parser.parse_args()
    out = args.output.resolve()
    if args.aggregate:
        if args.reference or args.candidate or args.surfaces:
            parser.error("Use --aggregate with --output only")
        data = [p.read_bytes() for p in args.aggregate]
        check(len(set(data)) == len(data), "Duplicate result")
        result = aggregate([json.loads(value) for value in data])
    else:
        if args.reference is None or args.candidate is None:
            parser.error("Supply --reference and --candidate, or --aggregate")
        a, b = args.reference.resolve(), args.candidate.resolve()
        check(a != b and all(root not in out.parents for root in (a, b)), "Use independent paths")
        result = {"volume": volume(a, b)}
        if args.surfaces:
            result["surfaces"] = surfaces(a, b, result["volume"])
    content = json.dumps(result, allow_nan=False, indent=2)
    with out.open("x", encoding="utf-8") as f:
        f.write(content + "\n")


if __name__ == "__main__":
    main()
