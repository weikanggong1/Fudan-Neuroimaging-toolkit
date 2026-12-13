"""Reuse the verified BIDS volume and subject geometry, time the complete MSMSulc surface stage."""

import argparse
import json
import os
import socket
import shutil
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from fnit import FNIT_fMRISurface_pipeline
from validation.standard.anatomy import digest
from validation.standard.prepare_data import SUBJECTS, verify_subject
from validation.standard.run import provenance, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "volume", "surfaces", "wb", "assets", "out"]:
        p.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument("--subject", choices=SUBJECTS, required=True)
    a = p.parse_args()
    # Two concurrent hemispheres, one host worker each. BLAS must not nest teams.
    expected = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if any(os.environ.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Set the surface benchmark environment before starting Python: {expected}")
    sub = a.subject
    verify_subject(a.data, sub)
    prior = a.volume / sub
    record = json.loads((prior / "candidate.json").read_text())
    raw = a.data / sub / "ses-test" / "anat" / f"{sub}_ses-test_T1w.nii.gz"
    if record["subject"] != sub or record["inputs"][raw.name] != digest(raw):
        raise ValueError("Wrong anatomical volume")
    out = a.out / sub
    out.mkdir(parents=True, exist_ok=False)
    root = out / "derivatives"
    shutil.copytree(prior / "derivatives", root)
    for k in ["preproc_t1w", "preproc_mni"]:
        space = "T1w" if k.endswith("t1w") else "MNI152NLin6Asym"
        (path,) = root.glob(f"**/*space-{space}*desc-preproc_bold.nii.gz")
        if digest(path) != record["outputs"][k]:
            raise ValueError("Wrong preprocessed volume")
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / props.total_memory), dev)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = FNIT_fMRISurface_pipeline(
        bids_root=a.data,
        derivatives_root=root,
        subject=sub[4:],
        session="test",
        task="fingerfootlips",
        hcp_assets_dir=a.assets,
        recon_all=a.surfaces / sub,
        recon_all_backend="provided",
        signal="preproc",
        auto_volume=False,
        device=str(dev),
        wb_command=a.wb,
        parallel=True,
        cpu_threads=2,
        msm_config=a.assets / "MSMConfig/MSMSulcStrainFinalconf",
        msmsulc_qc_policy="report",
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    if result.volume_executed or not 0 < peak <= 20_000_000_000:
        raise ValueError("Unexpected execution or memory use")
    series = nib.load(result.dtseries)
    if series.shape != (184, 91282) or not np.isfinite(series.dataobj).all():
        raise ValueError("Invalid CIFTI")
    for path in [result.left, result.right]:
        frames = nib.load(path).darrays
        if len(frames) != 184 or any(
            t.data.shape != (32492,) or not np.isfinite(t.data).all() for t in frames
        ):
            raise ValueError("Invalid hemisphere series")
    outputs = {
        k: digest(getattr(result, k))
        for k in ["dtseries", "left", "right", "metadata", "qc_report"]
    }
    data = dict(
        **provenance(),
        subject=sub,
        host=socket.gethostname(),
        config=digest(a.assets / "MSMConfig/MSMSulcStrainFinalconf"),
        fnit_s=elapsed,
        volume_s=record["fnit_s"],
        volume=digest(prior / "candidate.json"),
        stages=result.timing_seconds,
        allocated=peak,
        wb=digest(a.wb),
        gpu=props.name,
        outputs=outputs,
        script=digest(__file__),
    )
    write(out / "candidate.json", data)
    print(sub, elapsed, peak, flush=True)


if __name__ == "__main__":
    main()
