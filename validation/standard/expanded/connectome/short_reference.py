"""Independent short reference only. Does not import or call FNIT."""

import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path as P

import nibabel as nib
import numpy as np

root = P(sys.argv[1]).resolve()
out = P(sys.argv[2]).resolve()
bin_dir = root / "workspaces/connectome_1213/mrref/bin"
out.mkdir(parents=True, exist_ok=False)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


def cmd(k, name, *args):
    c = [str(bin_dir / name), *map(str, args), "-nthreads", "1", "-quiet"]
    with open(folder / (k + ".log"), "w") as f:
        start = time.perf_counter()
        p = subprocess.run(c, cwd=folder, stdout=f, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
    calls[k] = {"argv": c, "seconds": elapsed, "returncode": p.returncode}
    save(folder / "calls.json", calls)
    p.check_returncode()


versions = {}
for b in ("tckgen", "tcksample", "tck2connectome"):
    v = subprocess.check_output(
        [str(bin_dir / b), "-version"], stderr=subprocess.STDOUT, text=True
    )
    versions[b] = {"sha256": sha(bin_dir / b), "version": v.strip().splitlines()[0]}
save(out / "versions.json", versions)
for num in map(int, sys.argv[3:]):
    s = f"sub-{num:02d}"
    folder = out / s
    folder.mkdir()
    calls = {}
    atlas_dir = root / "runs/connectome_1213/merged/cpu" / s
    atlas = atlas_dir / "atlas.nii.gz"
    timing = read(atlas_dir / "timing.json")
    paths = list(
        (root / "runs/standard_v1").glob("batch*/" + s + "/FNIT_dtifit/1/record.json")
    )
    assert len(paths) == 1
    d = paths[0].parent
    rec = read(paths[0])
    assert timing["subject"] == rec["subject"] == s and rec["stage"] == "complete"
    di = P(rec["command"][rec["command"].index("-k") + 1])
    assert di.parent.name == s
    src = read(di.parent / "inputs.json")
    assert src["sha256"]["raw_t1"] == timing["t1_sha256"]
    assert sha(atlas) == timing["outputs"]["atlas"]
    fa = d / "native_FA.nii.gz"
    v1 = d / "native_V1.nii.gz"
    FA = nib.load(fa)
    V = nib.load(v1)
    assert np.allclose(FA.affine, V.affine) and np.linalg.det(FA.affine[:3, :3]) < 0
    assert (
        np.allclose(FA.affine, nib.load(di).affine)
        and FA.shape == V.shape[:3] == nib.load(di).shape[:3]
    )
    assert V.shape[-1] == 3
    # FSL dtifit V1 is stored in scaled voxel axes. These inputs are LAS.
    # Map to scanner RAS and use FA as the magnitude for FACT.
    rot = V.affine[:3, :3] / np.array(V.header.get_zooms()[:3])[None, :]
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
    f = FA.get_fdata(dtype=np.float32)
    v = V.get_fdata(dtype=np.float32)
    assert np.isfinite(v).all() and np.isfinite(f).all()
    fp = folder / "peaks.nii"
    seed = folder / "seed.nii"
    tracks = folder / "shared.tck"
    nib.save(nib.Nifti1Image((v @ rot.T.astype("f4")) * f[..., None], V.affine), fp)
    nib.save(nib.Nifti1Image((f >= 0.35).astype("u1"), V.affine), seed)
    cmd(
        "fixture",
        "tckgen",
        fp,
        tracks,
        "-algorithm",
        "FACT",
        "-cutoff",
        "0.15",
        "-angle",
        "45",
        "-minlength",
        "10",
        "-maxlength",
        "250",
        "-seed_image",
        seed,
        "-seeds",
        "4096",
        "-select",
        "0",
    )
    cmd(
        "sample", "tcksample", tracks, fa, "sample.txt", "-precise", "-stat_tck", "mean"
    )
    for k, args in [
        ("count", []),
        ("mean_length", ["-scale_length", "-stat_edge", "mean"]),
        ("mean_fa", ["-scale_file", "sample.txt", "-stat_edge", "mean"]),
    ]:
        cmd(
            k,
            "tck2connectome",
            tracks,
            atlas,
            k + ".csv",
            "-symmetric",
            "-assignment_radial_search",
            "4",
            *args,
        )
    names = ["shared.tck", "sample.txt", "count.csv", "mean_length.csv", "mean_fa.csv"]
    save(
        folder / "binding.json",
        {
            "case": num,
            "host": socket.gethostname(),
            "fa": str(fa),
            "atlas": str(atlas),
            "fa_hash": sha(fa),
            "v1_hash": sha(v1),
            "atlas_hash": sha(atlas),
            "dwi_hash": src["sha256"]["raw_dwi"],
            "t1_hash": timing["t1_sha256"],
            "source": sha(paths[0]),
            "fixture": {x: sha(folder / x) for x in names},
        },
    )
    print(
        s,
        "times",
        [round(c["seconds"], 4) for c in calls.values()],
        "n",
        len(np.atleast_1d(np.loadtxt(folder / "sample.txt"))),
        "kept",
        np.triu(np.loadtxt(folder / "count.csv", delimiter=",")).sum(),
        flush=True,
    )
