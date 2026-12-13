"""Compare three anatomy operations on an already parcellated public T1w."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import nibabel as nib
import numpy as np

from validation.standard.anatomy import digest

NAMES = ("five", "interface", "atlas")


def inputs(a, case):
    seg = a.subjects / case / "mri/aparc+aseg.mgz"
    report = json.loads((a.bindings / (case + "-binding.json")).read_text())
    if digest(seg) != report["files"]["mri/aparc+aseg.mgz"]["fs_sha256"]:
        raise ValueError("Segmentation does not match the FreeSurfer receipt")
    t1 = case + "_ses-test_T1w.nii.gz"
    original = a.data / case / "ses-test/anat" / t1
    if digest(original) != digest(a.download / t1):
        raise ValueError("T1 differs from the source of the supplied reconstruction")
    return seg, dict(t1_sha256=digest(original), input_sha256=digest(seg))


def paths(root):
    return {name: root / (name + ".nii.gz") for name in NAMES}


def cpu(a, seg, out, receipt):
    mr = a.mrtrix
    binaries = mr / "bin"
    atlas = mr / "share/mrtrix3/labelconvert/fs_default.txt"
    config = out / "mrtrix.conf"
    config.write_text("RealignTransform: false\nNIfTIUseSform: true\nNIfTIAutoLoadJSON: false\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MRTRIX_CONFIGFILE=str(config),
               MRTRIX_NTHREADS="2", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               PATH=str(binaries) + os.pathsep + os.environ["PATH"])
    files = paths(out)
    command = dict(
        five=[a.python, binaries/"5ttgen", "freesurfer", seg, files["five"],
              "-lut", a.lut, "-nocrop", "-sgm_amyg_hipp", "-nthreads", "2"],
        interface=[binaries/"5tt2gmwmi", files["five"], files["interface"], "-nthreads", "2"],
        atlas=[binaries/"labelconvert", seg, a.lut, atlas, files["atlas"], "-nthreads", "2"])
    identity = [a.python, a.lut, atlas, mr/"share/mrtrix3/_5ttgen/FreeSurfer2ACT_sgm_amyg_hipp.txt",
                binaries/"5ttgen", binaries/"5tt2gmwmi", binaries/"labelconvert"]
    receipt["references"] = {file.name: digest(file) for file in identity}
    receipt["commands"] = {name: list(map(str, cmd)) for name, cmd in command.items()}
    for name, args in command.items():
        with (out / (name + ".log")).open("x") as log:
            start = time.perf_counter()
            subprocess.run(args, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
            receipt["seconds"][name] = time.perf_counter() - start


def gpu(seg, out, receipt):
    import torch
    from fnit.connectome import freesurfer_five_tissue, gmwmi_from_five_tissue, fs_aparc_atlas
    from validation.standard.run import provenance
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / prop.total_memory))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    receipt.update(device=prop.name, torch=torch.__version__, source_sha256=provenance()["source_sha256"])
    files = paths(out)
    operations = dict(five=freesurfer_five_tissue, interface=gmwmi_from_five_tissue,
                      atlas=lambda data: fs_aparc_atlas(data)[0])
    with torch.inference_mode():
        for name, operation in operations.items():
            torch.cuda.synchronize()
            start = time.perf_counter()
            img = nib.load(files["five"] if name == "interface" else seg)
            array = img.get_fdata(dtype=np.float32)
            data = torch.as_tensor(array, device="cuda:0")
            result = operation(data)
            if not result.is_cuda:
                raise ValueError("Expected CUDA result")
            nib.save(nib.Nifti1Image(result.cpu().numpy(), img.affine), files[name])
            torch.cuda.synchronize()
            receipt["seconds"][name] = time.perf_counter() - start
            del array, img, result, data
    receipt.update(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("cpu", "gpu"))
    for key in ("data", "subjects", "bindings", "download", "out", "mrtrix", "python", "lut"):
        p.add_argument("--" + key, type=lambda s: Path(s).absolute(),
                       required=key not in ("mrtrix", "python", "lut"))
    p.add_argument("--subject", nargs="+", default=[f"sub-{i:02}" for i in range(4, 9)])
    a = p.parse_args()
    if a.role == "cpu" and not (a.python and a.mrtrix and a.lut):
        p.error("Specify --mrtrix, --python and --lut on the reference host")
    for case in a.subject:
        seg, receipt = inputs(a, case)
        receipt.update(subject=case, role=a.role, seconds={}, host=platform.node(),
                       script_sha256=digest(__file__))
        out = a.out / case
        out.mkdir(parents=True, exist_ok=False)
        if a.role == "cpu":
            cpu(a, seg, out, receipt)
        else:
            gpu(seg, out, receipt)
        receipt.update(outputs={name: digest(path) for name, path in paths(out).items()})
        (out/"timing.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        print(case, a.role, receipt["seconds"], flush=True)


if __name__ == "__main__":
    main()
