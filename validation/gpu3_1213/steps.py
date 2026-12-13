"""Time one real case separately and compare the repeated FNIT outputs."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

import fnit
from validation.standard.anatomy import digest
from validation.standard.group import _samples
from validation.standard.inputs import prepare
from validation.standard.metrics import compare
from validation.standard.prepare_data import SUBJECTS, verify_subject, verify_fixed
from validation.standard.run import provenance, timed


def profile_wmh(image, output, tf32):
    t, model = timed(lambda: fnit.FNIT_WMHSynthSeg(
        device="cuda:0", full_view_blocks=True, cudnn_tf32=tf32), "cuda:0")
    stamps = []

    def stamp(*args):
        torch.cuda.synchronize()
        stamps.append(perf_counter())

    model.model.register_forward_pre_hook(stamp)
    model.model.register_forward_hook(stamp)
    stamp()
    result = model(image)
    stamp()
    write, _ = timed(lambda: nib.save(result.segmentation, output))
    if len(stamps) != 6:
        raise ValueError("Expected exactly two whole-volume forwards")
    pre, first, between, second, post = np.diff(stamps).tolist()
    return dict(load_weights=t, preprocess=pre, forward=first, between=between,
                flipped_forward=second, postprocess=post, save=write)


def profile_rigid(inputs, output, hybrid):
    api, result = timed(lambda: fnit.FNIT_mri_robust_register(
        inputs["raw_t1"], inputs["fixed"], mode="rigid", saturation=50,
        device="cuda:0", ordered_cpu_irls=hybrid, pyramid_max_size=96,
        iterations_per_level=5, stop_distance=0.01), "cuda:0")
    save, _ = timed(lambda: result.transform.save(output))
    report = result.report
    if report["IRLS_device"] != ("cpu" if hybrid else "cuda:0"):
        raise ValueError("Wrong regression device")
    trace = [step for level in report["stages"] for step in level["steps"]]
    split = {key: report[key + "_seconds"] for key in ("load", "preparation", "pyramid")}
    for key in ("sampling", "design", "IRLS_QR"):
        split[key] = sum(step[key + "_seconds"] for step in trace)
    return dict(**split, other_api=api - sum(split.values()), save=save)


def profile_dictionary(inputs, output):
    samples = _samples(inputs)
    fit, result = timed(lambda: fnit.FNIT_dictionary_learning(
        {"bold": samples}, dicl_dim=8, max_iter=3, random_state=0, device="cuda:0"), "cuda:0")
    save, _ = timed(lambda: np.save(output, result["bold"], allow_pickle=False))
    return dict(fit_and_normalize=fit, save=save)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "inputs", "out", "wmh", "wmh-fp32", "rigid", "hybrid", "dictionary"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--subject", default="sub-06", choices=SUBJECTS)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    verify_subject(a.data, a.subject)
    verify_fixed(a.data, a.subject)
    inputs = prepare(a.data, a.inputs, a.subject)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    gpu = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / gpu.total_memory))
    info = dict(subject=a.subject, gpu=gpu.name, torch=torch.__version__,
                source_sha256=provenance()["source_sha256"], script_sha256=digest(__file__),
                threads=torch.get_num_threads(), results={})
    for task, name, extension, kind in (
        ("wmh", "WMHSynthSeg", "nii.gz", "labels"),
        ("wmh_fp32", "WMHSynthSeg", "nii.gz", "labels"),
        ("rigid", "mri_robust_register", "lta", "lta"),
        ("hybrid", "mri_robust_register", "lta", "lta"),
        ("dictionary", "dictionary_learning", "npy", "atoms"),
    ):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        path = a.out / f"{task}.{extension}"
        if kind == "labels":
            split = profile_wmh(inputs["raw_t1"], path, task == "wmh")
        elif kind == "lta":
            split = profile_rigid(inputs, path, task == "hybrid")
        else:
            split = profile_dictionary(inputs, path)
        prior = getattr(a, task) / a.subject / ("FNIT_" + name) / "1" / ("fnit." + extension)
        row = dict(step_seconds=split, allocated=torch.cuda.max_memory_allocated(),
                   reserved=torch.cuda.max_memory_reserved(), output_sha256=digest(path),
                   prior_sha256=digest(prior), versus_prior=compare(path, prior, kind))
        info["results"][task] = row
        print(task, split, flush=True)
    (a.out / "steps.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
