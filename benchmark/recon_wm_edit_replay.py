"""核验已冻结的白质编辑原版参考，单独报告首次和复用缓存的 FNIT 文件调用。"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mri", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    from fnit.recon_all import edit_wm_aseg_torch as edit, wm_remove_paths

    ref = json.loads((args.reference / "report.json").read_text())
    if ref["status"] != "complete" or ref["order"][0] != "native":
        raise ValueError("Need a completed recon_wm_aseg_independent report")
    if ref["threads"] != args.threads:
        raise ValueError("Thread counts differ")
    source = {key: args.mri / (key + ".mgz")
              for key in ("wm.seg", "brain", "aseg.presurf", "entowm")}
    if {key: sha(p) for key, p in source.items()} != ref["inputs_sha256"]:
        raise ValueError("The input files differ from the original command")
    original = args.reference / "0-native.mgz"
    if sha(original) != ref["records"][0]["output_sha256"]:
        raise ValueError("The reference output changed")
    expected = nib.load(original)
    truth = np.asarray(expected.dataobj)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.synchronize(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    results = {
        "scope": "single full white matter editing file API, first then two warm calls",
        "inputs": ref["inputs_sha256"],
        "reference_seconds": [row["file_api_wall_seconds"] for row in ref["records"]
                              if row["backend"] == "native"],
        "source": {m.__name__: sha(Path(m.__file__)) for m in (edit, wm_remove_paths)},
        "trials": [],
    }
    for k in range(3):
        output = args.output / f"trial-{k}.mgz"
        torch.cuda.synchronize(args.device)
        start = perf_counter()
        detail = edit.write_wm_asegedit_hybrid_diagnostic(
            wm_file=source["wm.seg"], brain_file=source["brain"],
            aseg_file=source["aseg.presurf"], entowm_file=source["entowm"],
            device=args.device, fill_seg_wm=True, output_file=output)
        torch.cuda.synchronize(args.device)
        seconds = perf_counter() - start
        image = nib.load(output)
        labels = np.asarray(image.dataobj)
        if (image.get_data_dtype() != expected.get_data_dtype() or
                not np.array_equal(image.affine, expected.affine) or labels.shape != truth.shape):
            raise ValueError("Grid or dtype mismatch")
        row = dict(index=k, seconds=seconds, different_voxels=int(np.count_nonzero(labels != truth)),
                   total=int(truth.size), sha256=sha(output),
                   stages=detail["timing_parts_seconds"], files=detail.get("file_stage_seconds"),
                   allocated=torch.cuda.max_memory_allocated(args.device))
        results["trials"].append(row)
        (args.output / "report.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if row["different_voxels"]:
            raise ValueError("WM label mismatch")


if __name__ == "__main__":
    from fnit.recon_all._command_pages import reconstruction_command_pages
    with reconstruction_command_pages():
        main()
