"""按半球和分区名核验软脑膜、折叠和灰白质对比度输出，离线运行。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np


DK = set("""bankssts caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform
inferiorparietal inferiortemporal isthmuscingulate lateraloccipital lateralorbitofrontal
lingual medialorbitofrontal middletemporal parahippocampal paracentral parsopercularis
parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral
precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal
superiortemporal supramarginal frontalpole temporalpole transversetemporal insula""".split())
HEMIS = ("lh", "rh")


def table(path, fields):
    rows = {}
    header = None
    for line in path.read_text().splitlines():
        if line.startswith("# ColHeaders"):
            header = line.split()[2:]
        elif line.strip() and not line.startswith("#"):
            if header is None:
                raise ValueError(f"No header in {path}")
            record = dict(zip(header, line.split(), strict=True))
            name = record["StructName"]
            if name in DK:
                if name in rows:
                    raise ValueError(f"Duplicate {name} in {path}")
                rows[name] = {k: float(record[k]) for k in fields}
    return rows


def curvature(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line.startswith("curv -- ") and "Index" in line:
            key = re.search(r"\((FI|ICIp|ICIn|ICIt)\)", line).group(1)
            rows[key] = float(line.split()[-1])
        if "<mean>" in line:
            key = line.split()[0]
            if key == "Raw":
                key = re.search(r"'[lr]h\.(\w+)'", line).group(1)
            mean, _, std, *_ = line.split(":", 1)[-1].split()
            rows[key+".mean"] = float(mean)
            rows[key+".std"] = float(std)
    expected = {"FI", "ICIp", "ICIn", "ICIt"} | {name+"."+suffix for name in
                ("curv", "sulc", "H", "K", "k1", "k2", "S", "C", "BE", "FI") for suffix in ("mean", "std")}
    if rows.keys() != expected or not np.isfinite(list(rows.values())).all():
        raise ValueError(f"Incomplete curvature statistics in {path}")
    return rows


def maps(root, hemi):
    surf = root/"surf"
    labels, _, names = fs.read_annot(str(root/"label"/f"{hemi}.aparc.annot"))
    mesh = fs.read_geometry(str(surf/f"{hemi}.white"))
    arr = np.asarray(nib.load(surf/f"{hemi}.w-g.pct.mgh").dataobj, np.float64).ravel()
    if not np.isfinite(arr).all() or len(arr) != len(labels) or len(arr) != len(mesh[0]):
        raise ValueError("vertex map mismatch")
    values = {}
    for i, name in enumerate(names):
        x = arr[labels == i]
        if name.decode() in DK and len(x):
            values[name.decode()] = {"map_mean": float(x.mean()), "map_std": float(x.std(ddof=1))}
    return mesh, arr, values


def paired(all_rows, expected, columns):
    a, b = all_rows
    common = sorted(set(a) & set(b) & expected)
    out = {"n": len(common), "expected": len(expected), "missing_candidate": sorted(expected-a.keys()),
           "missing_reference": sorted(expected-b.keys()), "fields": {}}
    for field in columns:
        pairs = {key: [a[key][field], b[key][field]] for key in common
                 if np.isfinite([a[key][field], b[key][field]]).all()}
        stats = {"n_finite": len(pairs), "nonfinite": sorted(set(common)-pairs.keys()), "values": pairs}
        if pairs:
            x, y = np.array(list(pairs.values())).T
            d = x-y
            nz = np.abs(y) > 0
            stats.update(mae=float(np.abs(d).mean()), bias=float(d.mean()), max_abs=float(np.abs(d).max()),
                         n_equal=int((x == y).sum()), worst=list(pairs)[int(np.abs(d).argmax())],
                         mape_n=int(nz.sum()), mape_pct=float(100*np.abs(d[nz]/y[nz]).mean()) if nz.any() else None)
        out["fields"][field] = stats
    return out


def evaluate(candidate, reference):
    roots = (candidate, reference)
    raw = [nib.load(p/"mri/rawavg.mgz") for p in roots]
    if (raw[0].shape != raw[1].shape or not np.allclose(raw[0].affine, raw[1].affine, atol=1e-3, rtol=0)
            or not np.array_equal(np.asarray(raw[0].dataobj), np.asarray(raw[1].dataobj))):
        raise ValueError("different rawavg grids or intensities, wrong subject or visit")
    result = {"candidate": candidate.name, "reference": reference.name,
              "rawavg_equal": True, "pairs": "[candidate, reference]", "same_mesh": {}}
    region_keys = {h+"."+name for h in HEMIS for name in DK}
    for suffix, columns in [("aparc.pial", ("NumVert","SurfArea","GrayVol","ThickAvg","ThickStd",
                                            "MeanCurv","GausCurv","FoldInd","CurvInd")),
                            ("w-g.pct", ("Mean","StdDev","Min","Max","Range","SNR"))]:
        rows = [{h+"."+region: row for h in HEMIS for region, row in
                 table(p/"stats"/f"{h}.{suffix}.stats", columns).items()} for p in roots]
        result[suffix] = paired(rows, region_keys, columns)
    summaries = [{h: curvature(p/"stats"/f"{h}.curv.stats") for h in HEMIS} for p in roots]
    result["curv"] = paired(summaries, set(HEMIS), summaries[0]["lh"].keys())
    whole = [{}, {}]
    for h in HEMIS:
        ab = [maps(p, h) for p in roots]
        for i, (_, _, values) in enumerate(ab):
            whole[i].update({h+"."+k: v for k, v in values.items()})
        (mesh_a, a, _), (mesh_b, b, _) = ab
        same = all(np.array_equal(x, y) for x, y in zip(mesh_a, mesh_b))
        result["same_mesh"][h] = dict(vertices=[len(a), len(b)], same_ordered_white=same)
        if same:
            result["same_mesh"][h].update(contrast_mae_pp=float(np.mean(abs(a-b))),
                                          contrast_max_abs_pp=float(np.max(abs(a-b))))
    result["contrast_map"] = paired(whole, region_keys, ("map_mean","map_std"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.candidate, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["candidate"], report["same_mesh"])
    for field in ("aparc.pial", "curv", "w-g.pct", "contrast_map"):
        print(field, report[field]["n"], {k: round(v["mae"], 8) for k, v in report[field]["fields"].items()
                                        if "mae" in v})
