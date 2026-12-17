"""Evaluate a directory of visits with optional independently computed references.

Run in the FNIT environment. An output directory is never used as an input
reference. Use --reuse to re-evaluate a previous run with unchanged inputs.
"""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path

import nibabel as nb
import numpy as np
import torch
from fnit.sienax import run


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(hashes, root):
    for name, expected in hashes.items():
        if Path(name).name != name or digest(root / name) != expected:
            raise ValueError(f"Input checksum mismatch for {name}")


def valid_mask(image, template):
    im = nb.load(image)
    if im.shape != template.shape or not np.allclose(im.affine, template.affine, atol=.001, rtol=0):
        raise ValueError("Skull image geometry differs")
    return np.asarray(im.dataobj) > 0


def tissue_reference(anat, folder):
    # fslstats -m -v reports the image mean to six decimal places, then
    # the total number of voxels and volume. No additional masking here.
    paths = {"pgrey": folder/"pgm.nii.gz", "vcsf": folder/"vcsf.nii.gz",
             "grey": anat/"T1_brain_pve_1.nii.gz", "white": anat/"T1_brain_pve_2.nii.gz"}
    result = {}
    for key, path in paths.items():
        im = nb.load(path)
        x = np.asarray(im.dataobj, dtype=np.float32)
        result[key] = round(float(x.mean(dtype=np.float64)), 6)*x.size*float(np.prod(im.header.get_zooms()))
    result["brain"] = result["grey"] + result["white"]
    return result


def compare(anat, dest, ref=None, ref_tissue=None):
    a, b = read(dest/"skull_qc.json"), read(dest/"tissue_qc.json")
    report = read(dest/"report.json")
    verify(a["input_hashes"], anat)
    verify(b["input_hashes"], anat)
    if (a["tissue_sha256"] != digest(dest/"tissue.json") or
            report["native_mm3"] != b["fields"] or
            any(report[k] != v for k,v in a["fields"].items())):
        raise ValueError("Results from different runs")
    row = {"vscale":report["vscale"], "native_seconds":report.get("seconds"),
           "tissue_seconds":b["seconds"], "peak_bytes":max(a["peak_allocated_bytes"],b["peak_allocated_bytes"])}
    row.update({"seconds_"+k:v for k,v in a["seconds"].items()})
    for prefix in ("native_mm3","normalised_mm3"):
        row.update({prefix+"_"+k:v for k,v in report[prefix].items()})
    if ref is not None:
        if (ref/"reference.json").is_file():
            ref_meta = read(ref/"reference.json")
            verify(ref_meta["inputs"], anat)
            if a["template_sha256"] != ref_meta["templates"]:
                raise ValueError("Reference template mismatch")
            row.update({"ref_seconds_"+k:v for k,v in ref_meta["seconds"].items()})
        matrix = np.loadtxt(ref/"pairreg3.mat")
        scale = float(np.linalg.det(matrix[:3,:3]))
        if matrix.shape != (4,4) or not np.isfinite(matrix).all() or scale <= 0:
            raise ValueError("Invalid reference affine")
        grid = nb.load(anat/"T1_iso.nii.gz")
        x,y = [valid_mask(f/"brain_skull.nii.gz",grid) for f in (dest,ref)]
        row.update(ref_vscale=scale, error_pct=100*(report["vscale"]/scale-1),
                   skull_dice=2*int((x&y).sum())/int(x.sum()+y.sum()))
    if ref_tissue is not None:
        if (ref_tissue/"tissue_reference.json").is_file():
            info = read(ref_tissue/"tissue_reference.json")
            verify(info["input_hashes"], anat)
            row["ref_tissue_seconds"] = info["seconds"]
        raw = tissue_reference(anat, ref_tissue)
        for k,v in raw.items():
            row["ref_native_mm3_"+k] = v
            if ref is not None:
                row["ref_normalised_mm3_"+k] = v*row["ref_vscale"]
    return row


def benchmark(root, assets, out, reference=None, reference_tissue=None, reuse=False):
    groups = sorted(root.glob("*/anat/T1_iso.nii.gz"))
    if not groups:
        raise ValueError("No visit directories containing anat/T1_iso.nii.gz")
    if any(out.resolve().is_relative_to(d.resolve()) for d in (root,assets,reference,reference_tissue) if d):
        raise ValueError("Use a separate output directory")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for index, source in enumerate(groups, start=1):
        anat = source.parent
        key = anat.parent.name
        dest = out/key
        if not (reuse and (dest/"report.json").exists()):
            run(anat,assets,dest)
        row = compare(anat,dest,reference/key if reference else None,
                      reference_tissue/key if reference_tissue else None)
        rows.append(dict(index=index,**row))
        print(index, row["vscale"], row.get("error_pct"), row.get("skull_dice"),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (out/"metrics.csv").open("w",encoding="utf-8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    result = dict(n=len(rows),metrics={})
    for k in keys:
        if k=="index":
            continue
        values=[r[k] for r in rows if r.get(k) is not None]
        if not values:
            continue
        result["metrics"][k]=dict(n=len(values),median=float(np.median(values)),
            mean=float(np.mean(values)),minimum=float(min(values)),maximum=float(max(values)))
        pairs=np.array([[r[k],r["ref_"+k]] for r in rows if k in r and "ref_"+k in r])
        if len(pairs):
            a,b=pairs.T
            delta=a-b
            result["metrics"][k].update(pairs=len(pairs),mae=float(np.mean(np.abs(delta))),
                rmse=float(np.sqrt(np.mean(delta**2))), r=float(np.corrcoef(a,b)[0,1])
                if len(a)>2 and a.std()>0 and b.std()>0 else None,
                mape=float(np.mean(np.abs(delta/b))*100) if np.all(b!=0) else None)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("root","assets","out","reference","reference-tissue"):
        cli.add_argument("--"+key,required=key in ("root","assets","out"),type=Path)
    cli.add_argument("--reuse",action="store_true")
    benchmark(**vars(cli.parse_args()))
