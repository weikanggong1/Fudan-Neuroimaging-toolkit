"""Score UKB frame selection and its propagation to the EDDY reference frame."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch

from fnit.eddy.ukb import run_ukb_eddy
from fnit.topup.ukb import prepare_ukb_topup, run_ukb_topup


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def timed(func, *args, **kwargs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = func(*args, **kwargs)
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def load_pair(ref_path, fnit_path):
    ref = nib.load(ref_path)
    fnit = nib.load(fnit_path)
    if ref.shape != fnit.shape or not np.allclose(ref.affine, fnit.affine, atol=1e-4, rtol=0):
        raise ValueError("NIfTI geometry mismatch")
    x, y = (v.get_fdata(dtype=np.float32) for v in (ref, fnit))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite voxel in either result")
    return x, y


def compare(ref, result, roi):
    x, y = load_pair(ref, result)
    x = x[roi].astype(np.float64).ravel()
    y = y[roi].astype(np.float64).ravel()
    return dict(n=x.size, mae=float(np.mean(abs(x-y))), r=float(np.corrcoef(x, y)[0, 1]),
                rmse=float(np.sqrt(np.mean((x-y)**2))))


def benchmark(raw, reference, output, weights=None):
    report = json.loads((reference / "report.json").read_text())
    if report["status"] != "complete":
        raise ValueError("Missing completed reference")
    inputs = {p.name: digest(p) for p in raw.iterdir() if p.is_file() and p.name.startswith(("AP.", "PA."))}
    required = {f"{s}.{suffix}" for s in ("AP", "PA") for suffix in ("nii.gz", "bval", "json")}
    if not required <= inputs.keys() or any(report["input_files"][p]["sha256"] != inputs[p] for p in required):
        raise ValueError("Input hashes differ")
    output.mkdir(parents=True, exist_ok=False)
    seconds = {}
    topup = output / "topup"
    if weights is None:
        prepared, seconds["prepare"] = timed(prepare_ukb_topup, raw, topup, device="cuda:0")
    else:
        (_, prepared), seconds["topup_with_prepare"] = timed(run_ukb_topup, raw, topup, device="cuda:0")
        (_, eddy_inputs), seconds["eddy_with_prepare"] = timed(
            run_ukb_eddy, raw, topup, output / "eddy", device="cuda:0",
            synthstrip_weights=weights, ref_scan_no=prepared["ap_index"], gp_seed=12345)
        if eddy_inputs["ref_scan_no"] != prepared["ap_index"]:
            raise ValueError("EDDY did not retain AP index")
    # No reference outputs or selection indices are passed to FNIT.
    refs = reference / "reference"
    x, y = load_pair(refs / "topup/B0_AP_PA.nii.gz", prepared["imain"])
    result = dict(inputs=inputs, seconds=seconds, device=torch.cuda.get_device_name(0),
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  reference_seconds=report["stages_seconds_excluding_gpu_queue"],
                  unequal=int(np.count_nonzero(x != y)))
    for stem in ("AP", "PA"):
        choice = report["choices"][stem]
        means = np.asarray(choice["mean_correlations"])
        scores = np.asarray(prepared[stem.lower()+"_scores"])
        index = prepared[stem.lower()+"_index"]
        if means.shape != scores.shape:
            raise ValueError("Candidate counts differ")
        result[stem] = dict(selected=index, expected=choice["selected_original_index"],
                            scores=scores.tolist(), target=means.tolist(),
                            max_error=float(abs(means-scores).max()))
    if weights is not None:
        roi = nib.load(refs / "eddy/nodif_brain_mask.nii.gz").get_fdata() > 0
        for name, rel in (("field", "topup/fieldmap_fout.nii.gz"),
                          ("corrected", "topup/fieldmap_iout.nii.gz"),
                          ("eddy", "eddy/data.nii.gz")):
            result[name] = compare(refs / rel, output / rel, roi)
    (output / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "reference", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1, 20e9 / torch.cuda.get_device_properties(0).total_memory))
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    print(benchmark(**vars(args)), flush=True)


if __name__ == "__main__":
    main()
