"""Real MNI grey-matter volumes to both fsaverage7 cortices.
Workbench -trilinear is a separate numerical reference, not the CBIG MATLAB pipeline.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from fnit import FNIT_convert_space
from scipy.io import loadmat
from scipy.ndimage import map_coordinates
from validation.standard.anatomy import digest
from validation.standard.prepare_data import SUBJECTS
from validation.standard.run import provenance, write


def geometry(assets, out):
    result = {}
    for hemi in "LR":
        path = (
            assets
            / "rf_ants"
            / f"{hemi.lower()}h.avgMapping_allSub_RF_ANTs_MNI152_orig_to_fsaverage.mat"
        )
        xyz = np.asarray(loadmat(path)["ras"].T, dtype=np.float64)
        if xyz.shape != (163842, 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid RF-ANTs vertex mapping")
        template = (
            assets
            / "hcp_2017"
            / "resample_fsaverage"
            / f"fsaverage_std_sphere.{hemi}.164k_fsavg_{hemi}.surf.gii"
        )
        mesh = nib.load(template)
        (coords,) = mesh.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
        if coords.data.shape != xyz.shape:
            raise ValueError("Unexpected mesh density")
        coords.data = xyz.astype(np.float32)
        coords.meta["GeometricType"] = "Anatomical"
        mesh_path = out / f"{hemi}.sampling.surf.gii"
        nib.save(mesh, mesh_path)
        result[hemi] = (xyz, mesh_path, digest(path), digest(template))
    return result


def run(a, table, s):
    source = a.vbm / s / "T1_GM_to_template_GM.nii.gz"
    vbm = json.loads((a.vbm / s / "candidate.json").read_text())
    if vbm["subject"] != s or digest(source) != vbm["outputs"][source.name]:
        raise ValueError("Mismatched VBM input")
    out = a.out / s
    out.mkdir()
    record = dict(subject=s, source_sha256=digest(source))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for mode in ["fnit", "workbench"] if SUBJECTS.index(s) % 2 else ["workbench", "fnit"]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        if mode == "fnit":
            paths = FNIT_convert_space(
                source=source,
                source_space="MNI152",
                target_space="fsaverage7",
                output_dir=out / "gpu",
                assets_dir=a.assets,
                device="cuda:0",
            )
            torch.cuda.synchronize()
        else:
            for h in "LR":
                subprocess.run(
                    [
                        a.wb,
                        "-volume-to-surface-mapping",
                        source,
                        table[h][1],
                        out / f"{h}.func.gii",
                        "-trilinear",
                    ],
                    check=True,
                    timeout=300,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4"),
                )
        record[mode + "_s"] = time.perf_counter() - start
    record["allocated"] = torch.cuda.max_memory_allocated()
    if not 0 < record["allocated"] <= 20_000_000_000:
        raise ValueError("Invalid CUDA peak")
    image = nib.load(source)
    values = np.asarray(image.dataobj, np.float64)
    refs = []
    for h, p in zip("LR", paths):
        ijk = nib.affines.apply_affine(np.linalg.inv(image.affine), table[h][0])
        cpu = map_coordinates(values, ijk.T, order=1, mode="constant", cval=np.nan, prefilter=False)
        gpu = nib.load(p).darrays[0].data
        wb = nib.load(out / f"{h}.func.gii").darrays[0].data
        if not (gpu.shape == wb.shape == cpu.shape == (163842,)):
            raise ValueError("Grid mismatch")
        valid = np.isfinite(cpu)
        if (
            not np.array_equal(np.isnan(gpu), ~valid)
            or not np.isfinite(wb).all()
            or not np.isfinite(gpu[valid]).all()
        ):
            raise ValueError("Support/finite mismatch")
        refs.append(np.stack([gpu[valid], cpu[valid], wb[valid]]))
        record[h] = dict(
            valid=int(valid.sum()),
            outside=int((~valid).sum()),
            candidate=digest(p),
            workbench=digest(out / f"{h}.func.gii"),
        )
    gpu, cpu, wb = np.concatenate(refs, axis=1)
    for name, ref in [("scipy", cpu), ("wb", wb)]:
        error = np.abs(gpu - ref)
        record[name] = dict(
            mae=float(error.mean()),
            max_abs=float(error.max()),
            r=float(np.corrcoef(gpu, ref)[0, 1]),
        )
    write(out / "record.json", record)
    print(s, record["fnit_s"], record["workbench_s"], record["wb"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("vbm", "assets", "wb", "out"):
        p.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--subject", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    a = p.parse_args()
    if len(set(a.subject)) != len(a.subject):
        p.error("duplicate subject")
    a.out.mkdir(parents=True)
    table = geometry(a.assets, a.out)
    write(
        a.out / "environment.json",
        dict(
            **provenance(),
            gpu=torch.cuda.get_device_name(),
            wb=digest(a.wb),
            script=digest(__file__),
            geometry={k: v[2:] for k, v in table.items()},
        ),
    )
    for s in a.subject:
        run(a, table, s)


if __name__ == "__main__":
    main()
