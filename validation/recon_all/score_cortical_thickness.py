"""Compare cortical thickness in matched FNIT and FreeSurfer subject folders.

Pass one or more --pair FNIT_DIR FREESURFER_DIR. Pair only reconstructions of
the same input scan. This scorer reads finished outputs and never runs either
reconstruction. No filenames or subject identifiers appear in the result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel.freesurfer as fs
import numpy as np

REGIONS = """bankssts caudalanteriorcingulate caudalmiddlefrontal cuneus
entorhinal fusiform inferiorparietal inferiortemporal isthmuscingulate
lateraloccipital lateralorbitofrontal lingual medialorbitofrontal middletemporal
parahippocampal paracentral parsopercularis parsorbitalis parstriangularis
pericalcarine postcentral posteriorcingulate precentral precuneus
rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal
superiortemporal supramarginal frontalpole temporalpole transversetemporal insula""".split()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def read_dk(path, *, fnit):
    root = Path(path)
    if fnit:
        report = json.loads((root / "fnit-native-free-run.json").read_text())
        _require(report["status"] == "complete" and report["mesh_validation"]["status"] == "passed"
                 and report["extended_output_validation"]["present"] == 261
                 and not report["native_programs_used"], "Incomplete FNIT output")
    else:
        scripts = root / "scripts"
        _require((scripts / "recon-all.done").is_file() and not (scripts / "recon-all.error").exists(),
                 "FreeSurfer did not finish successfully")
    values = []
    for hemi in ("lh", "rh"):
        stats = root / "stats" / f"{hemi}.aparc.stats"
        records = {}
        for line in stats.read_text().splitlines():
            fields = line.split()
            if not fields or fields[0] not in REGIONS:
                continue
            _require(fields[0] not in records and len(fields) >= 6 and int(fields[1]) > 0,
                     "Repeated or empty DK region")
            records[fields[0]] = [float(fields[i]) for i in (4, 3, 2)]
        _require(len(records) == 34, "Missing DK region")
        data = np.asarray([records[name] for name in REGIONS])
        _require(np.isfinite(data).all(), "Nonfinite DK measurement")
        if fnit:
            t = fs.read_morph_data(root / "surf" / f"{hemi}.thickness").astype(np.float64)
            labels, _, names = fs.read_annot(root / "label" / f"{hemi}.aparc.annot")
            _require(len(t) == len(labels) == 163842 and np.isfinite(t).all()
                     and t.min() >= 0 and t.max() <= 5, "Invalid ico7 thickness")
            for name in REGIONS:
                members = labels == names.index(name.encode())
                _require(members.any() and abs(t[members].mean() - records[name][0]) <= .000501,
                         "Vertex values and ThickAvg disagree")
        values.append(data)
    return np.concatenate(values)


def summarize(fnit, reference):
    """Inputs have shape (people, 68, 3) in thickness, volume, area order."""
    a, b = np.asarray(fnit, dtype=float), np.asarray(reference, dtype=float)
    _require(a.ndim == 3 and len(a) and a.shape[1:] == (68, 3) and a.shape == b.shape
             and np.isfinite(a).all() and np.isfinite(b).all(), "Incomplete paired data")
    output = {"people": len(a)}
    for i, key in enumerate(("ThickAvg_mm", "GrayVol_mm3", "SurfArea_mm2")):
        x, y = a[:, :, i], b[:, :, i]
        delta = x - y
        _require((x.std(axis=1) > 0).all() and (y.std(axis=1) > 0).all(), "Constant map")
        output[key] = {
            "mean_subject_mae": float(np.abs(delta).mean()),
            "mean_subject_rmse": float(np.sqrt((delta ** 2).mean(axis=1)).mean()),
            "mean_bias": float(delta.mean()),
            "mean_within_subject_r": float(np.mean([np.corrcoef(u, v)[0, 1] for u, v in zip(x, y)])),
        }
    return output


def surface_distances(fnit, reference):
    """Mean and 95th percentile nearest-vertex distances, in scanner RAS mm.

    Weight each hemisphere and direction equally, regardless of tessellation.
    This compares mesh samples, not distances to triangle interiors.
    """
    import nibabel as nib
    from scipy.spatial import cKDTree

    roots = (Path(fnit), Path(reference))
    transforms = []
    for root in roots:
        image = nib.load(root / "mri" / "orig.mgz")
        transforms.append(image.affine @ np.linalg.inv(image.header.get_vox2ras_tkr()))
    result = {}
    for surface in ("white", "pial"):
        distances = []
        for hemi in ("lh", "rh"):
            vertices = []
            for root, matrix in zip(roots, transforms):
                xyz, _ = fs.read_geometry(root / "surf" / f"{hemi}.{surface}")
                _require(len(xyz) > 0 and np.isfinite(xyz).all(), "Invalid mesh")
                vertices.append(nib.affines.apply_affine(matrix, xyz))
            for source, target in (vertices, vertices[::-1]):
                d, _ = cKDTree(target).query(source, workers=1)
                distances.append([d.mean(), np.percentile(d, 95)])
        result[surface] = dict(zip(("mean_mm", "mean_directional_p95_mm"),
                                   np.mean(distances, axis=0).tolist()))
    return result


def mean_distances(scans):
    return {key: {metric: float(np.mean([scan[key][metric] for scan in scans]))
                  for metric in fields} for key, fields in scans[0].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True,
                        metavar=("FNIT_DIR", "FREESURFER_DIR"))
    parser.add_argument("--surfaces", action="store_true",
                        help="Also compare both meshes using orig.mgz and scanner RAS coordinates.")
    args = parser.parse_args()
    for column in zip(*args.pair):
        _require(len(set(p.resolve() for p in column)) == len(column), "Duplicate folder")
    measured, original = [], []
    for a, b in args.pair:
        _require(a.resolve() != b.resolve(), "Identical subject folders")
        measured.append(read_dk(a, fnit=True))
        original.append(read_dk(b, fnit=False))
    scores = summarize(measured, original)
    if args.surfaces:
        scores["symmetric_vertex_distance"] = mean_distances(
            [surface_distances(a, b) for a, b in args.pair])
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
