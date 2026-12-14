"""Compute paired changes on the union of voxels carrying a DK label.

The three images must already share the conformed grid. This audit does not
resample, reassign or mask away single-sided cortical voxels.
"""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .dk_error_decomposition import LABELS, check, read_map
else:
    from dk_error_decomposition import LABELS, check, read_map


def transitions(a, b, c):
    """Count correct, gained, lost and persistent errors per voxel and per parcel."""
    check(a.shape == b.shape == c.shape, "Label map shape mismatch")
    allowed = np.zeros(65536, dtype=np.int32)
    allowed[list(LABELS)] = np.arange(1, len(LABELS) + 1)
    classes = len(LABELS) + 1
    # Axes are official, previous, current. All non-cortical labels map to 0.
    cube = np.zeros((classes,) * 3, dtype=np.int64)
    for arr in (a, b, c):
        check(np.issubdtype(arr.dtype, np.integer) and arr.min() >= 0 and arr.max() < len(allowed),
              "Out of range labels")
    for start in range(0, a.size, 1 << 20):
        sl = slice(start, start + (1 << 20))
        x, y, z = (allowed[t.flat[sl]] for t in (a, b, c))
        code = (x * classes + y) * classes + z
        cube += np.bincount(code, minlength=cube.size).reshape(cube.shape)
    cube[0, 0, 0] = 0
    i, j, k = np.indices(cube.shape)
    gained = int(cube[(i != j) & (i == k)].sum())
    lost = int(cube[(i == j) & (i != k)].sum())
    stable = int(cube[(i == j) & (i == k)].sum())
    persistent = int(cube[(i != j) & (i != k)].sum())
    result = dict(cortical_union=int(cube.sum()), corrected=gained, newly_wrong=lost,
                  net=gained-lost, stable_correct=stable, still_wrong=persistent)
    check(sum((gained, lost, stable, persistent)) == result["cortical_union"],
          "Unexpected voxel partition")
    old = cube.sum(axis=2)
    new = cube.sum(axis=1)
    regions = []
    for index, label in enumerate(LABELS, 1):
        ref = int(old[index].sum())
        check(ref > 0, "Missing reference DK region")
        true_old, true_new = int(old[index, index]), int(new[index, index])
        cnt_old, cnt_new = int(old[:, index].sum()), int(new[:, index].sum())
        regions.append(dict(label=int(label), reference=ref, previous=cnt_old, current=cnt_new,
                            dice_before=2*true_old/(ref + cnt_old), dice_after=2*true_new/(ref + cnt_new),
                            rescued=int(true_new - cube[index, index, index]),
                            missed_after=int(true_old - cube[index, index, index])))
    result["regions"] = regions
    return result


def compare(reference, previous, current):
    check(len({p.resolve() for p in (reference, previous, current)}) == 3, "Distinct directories required")
    image, a = read_map(reference, "aparc+aseg")
    _, b = read_map(previous, "aparc+aseg", image)
    _, c = read_map(current, "aparc+aseg", image)
    return transitions(a, b, c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "previous", "current", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    folders = (args.reference, args.previous, args.current)
    check(all(p.resolve() not in args.output.resolve().parents for p in folders),
          "Write the report outside subject folders")
    result = compare(*folders)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
