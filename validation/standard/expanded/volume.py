"""Time complete BIDS derivatives. No CPU baseline inferred."""

import argparse
import json
import socket
import time
from pathlib import Path

import fnit
import nibabel as nib
import numpy as np
import torch
from validation.standard.anatomy import digest
from validation.standard.prepare_data import SUBJECTS, verify_subject
from validation.standard.run import provenance, write


def asset(path):
    catalog = Path(fnit.__file__).with_name("_release_asset_catalog.json")
    entries = json.loads(catalog.read_text())["assets"]
    (entry,) = [
        row for row in entries if row["name"] in (path.name, "templateflow--fmriprep--" + path.name)
    ]
    if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
        raise ValueError(f"Asset mismatch: {path.name}")
    return entry["sha256"]


def check(result, ref):
    outputs = {}
    for key in (
        "clean_native",
        "clean_mni",
        "preproc_t1w",
        "preproc_mni",
        "mask_mni",
        "motion_pull",
        "mni_pull",
        "bbr_matrix",
        "t1_brain",
        "bold_reference",
        "metadata",
    ):
        path = Path(getattr(result, key))
        outputs[key] = digest(path)
        if key.startswith(("clean_", "preproc_", "mask_")):
            a = nib.load(path)
            if key.endswith("_mni") and (
                a.shape[:3] != ref.shape or not np.allclose(a.affine, ref.affine, rtol=0, atol=1e-4)
            ):
                raise ValueError("MNI grid mismatch")
            data = np.asarray(a.dataobj)
            if key == "mask_mni":
                if a.ndim != 3 or not np.isin(data, [0, 1]).all():
                    raise ValueError("Invalid MNI mask")
            elif a.ndim != 4 or a.shape[-1] != 184 or not np.isclose(a.header.get_zooms()[3], 2.5):
                raise ValueError("Frame count or TR mismatch")
            if not np.isfinite(data).all() or not data.any():
                raise ValueError("Invalid image values")
            del data
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "out", "template", "mask", "weights"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--subject", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    a = p.parse_args()
    if len(set(a.subject)) != len(a.subject):
        p.error("duplicate subject")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / props.total_memory), dev)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    ref = nib.load(a.template)
    hashes = {q.name: asset(q) for q in (a.template, a.mask, a.weights)}
    a.out.mkdir(parents=True, exist_ok=False)
    write(
        a.out / "environment.json",
        dict(
            **provenance(),
            host=socket.gethostname(),
            gpu=props.name,
            script=digest(__file__),
            assets=hashes,
            subjects=a.subject,
        ),
    )
    for sub in a.subject:
        verify_subject(a.data, sub)
        work = a.out / sub
        work.mkdir()
        raw = a.data / sub / "ses-test"
        (bold,) = (raw / "func").glob("*_task-fingerfootlips_bold.nii.gz")
        (t1,) = (raw / "anat").glob("*_T1w.nii.gz")
        if nib.load(bold).shape[-1] != 184:
            raise ValueError("Expected all 184 frames")
        hashes = {p.name: digest(p) for p in (t1, bold, bold.with_suffix("").with_suffix(".json"))}
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()
        print("start", sub, time.strftime("%FT%T"), flush=True)
        start = time.perf_counter()
        result = fnit.FNIT_fMRIVolume_pipeline(
            bids_root=a.data,
            derivatives_root=work / "derivatives",
            subject=sub[4:],
            session="test",
            task="fingerfootlips",
            mni_template=a.template,
            mni_brain_mask=a.mask,
            registration_backend="fnirt",
            synthstrip_weights=a.weights,
            ica_n_components=10,
            slice_timing=False,
            device=str(dev),
            reuse_anatomical=False,
        )
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(dev)
        if not 0 < peak <= 20_000_000_000:
            raise ValueError("Invalid peak GPU allocation")
        outputs = check(result, ref)
        write(
            work / "candidate.json",
            dict(
                subject=sub,
                fnit_s=wall,
                allocated=peak,
                device=str(dev),
                inputs=hashes,
                outputs=outputs,
                frames=184,
                stages=result.timing_seconds,
            ),
        )
        print(sub, wall, peak, flush=True)


if __name__ == "__main__":
    main()
