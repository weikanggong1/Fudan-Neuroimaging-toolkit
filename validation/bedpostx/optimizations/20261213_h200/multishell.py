"""Independent ds003138 default model check, using one fixed, corrected acquisition."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import nibabel as nib
import numpy as np
import torch

from benchmark import BASELINE_SHA, baseline, compare, profile
from reference import digest, SEEDS


FILES = ("corrected.nii", "corrected.bvec", "bval", "mask.nii")
INPUTS = ("data.nii.gz", "nodif_brain_mask.nii.gz", "bvals", "bvecs")
MAPS = ("f1", "f2", "f3", "d", "S0")
CONFIG = dict(model=2, nfibres=3, burnin=1000, njumps=1250, sample_every=25,
              ard_weight=1., seed=SEEDS[0], chunk_size=16384)


def prepare(source, root):
    manifest = Path(__file__).resolve().parents[3]/"standard"/"advanced_dwi.public.json"
    expected = json.loads(manifest.read_text())["inputs"]
    hashes = {k: digest(source/k) for k in FILES}
    if any(hashes[k] != expected[k] for k in FILES):
        raise ValueError("Input differs from the frozen EDDY corrected acquisition")
    roi = root/"roi"
    roi.mkdir(parents=True, exist_ok=False)
    image, mask = (nib.load(source/k) for k in ("corrected.nii", "mask.nii"))
    crop = tuple(slice(n//2-4, n//2+4) for n in mask.shape)
    if (image.shape != (120, 120, 68, 52) or mask.shape != image.shape[:3]
            or not np.allclose(mask.affine, image.affine, rtol=0, atol=1e-4)
            or not np.all(mask.dataobj[crop] == 1)):
        raise ValueError("Expected a matched 52-volume acquisition and 512 valid voxels")
    nib.save(image.slicer[crop], roi/INPUTS[0])
    nib.save(mask.slicer[crop], roi/INPUTS[1])
    shutil.copyfile(source/"bval", roi/"bvals")
    shutil.copyfile(source/"corrected.bvec", roi/"bvecs")
    inputs = {k: digest(roi/k) for k in INPUTS}
    (root/"inputs.json").write_text(json.dumps(dict(source_sha256=hashes, inputs=inputs)))


def reference(root, seed):
    roi = root/"roi"
    out = root/str(seed)
    out.mkdir()
    cmd = ["xfibres", "-k", str(roi/INPUTS[0]), "-m", str(roi/INPUTS[1]),
           "-b", str(roi/"bvals"), "-r", str(roi/"bvecs"), f"--ld={out}", "--forcedir",
           "--nospat", "--nf=3", "--model=2", "--fudge=1.0", "--burnin=1000",
           "--njumps=1250", "--sampleevery=25", f"--seed={seed}"]
    with (out/"xfibres.log").open("w") as log:
        t = time.perf_counter()
        subprocess.run(cmd, check=True, env=dict(os.environ, FSLOUTPUTTYPE="NIFTI", CUDA_VISIBLE_DEVICES=""),
                       stdout=log, stderr=subprocess.STDOUT, cwd=out, timeout=1200)
        elapsed = time.perf_counter()-t
    receipt = dict(seed=seed, reference_s=elapsed, executable=digest(shutil.which(cmd[0])),
                   maps={k: digest(out/f"mean_{k}samples.nii") for k in MAPS})
    (out/"receipt.json").write_text(json.dumps(receipt, indent=2))
    print("xfibres", seed, elapsed, flush=True)


def fit(root, path):
    from fnit.bedpostx import core
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 19e9/torch.cuda.get_device_properties(0).total_memory), 0)
    modules = [("baseline", baseline(path)), ("candidate", core)]
    for key, module in modules:
        module.TorchBEDPOSTX(device="cuda:0", **dict(CONFIG, burnin=10, njumps=25))(
            root/"roi", root/"warmup"/key)
    output = dict(config=CONFIG, baseline_core=BASELINE_SHA, candidate_core=digest(core.__file__),
                  script=digest(__file__), torch=torch.__version__, gpu=torch.cuda.get_device_name())
    for key, module in modules:
        from collections import defaultdict
        times = defaultdict(float)
        with profile(module, times):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.perf_counter()
            result = module.TorchBEDPOSTX(device="cuda:0", **CONFIG)(root/"roi", root/key)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-t
        outputs = {file.name: digest(file) for file in (root/key).glob("*.nii.gz")}
        if len(outputs) != 19 or result.nvoxels != 512 or result.nsamples != 50:
            raise ValueError("Unexpected output")
        output[key] = dict(seconds=elapsed, init_s=times["initialization"],
                           sampling_s=times["fit"]-times["initialization"],
                           io_and_post_s=elapsed-times["fit"], peak_bytes=torch.cuda.max_memory_allocated(),
                           reserved_bytes=torch.cuda.max_memory_reserved(), outputs=outputs)
        print(key, elapsed, flush=True)
    (root/"fnit.json").write_text(json.dumps(output))


def review(root, target):
    report = json.loads((root/"fnit.json").read_text())
    report.update(json.loads((root/"inputs.json").read_text()))
    for key in ("baseline", "candidate"):
        if report[key]["outputs"] != {file.name: digest(file) for file in (root/key).glob("*.nii.gz")}:
            raise ValueError("Output changed")
    if report["candidate"]["outputs"] != report["baseline"]["outputs"]:
        raise ValueError("Posterior files differ")
    report["output_sha256"] = report["candidate"].pop("outputs")
    report["identical_files"] = len(report["baseline"].pop("outputs"))
    report["baseline_ratio"] = report["baseline"]["seconds"]/report["candidate"]["seconds"]
    controls = [root/str(seed) for seed in SEEDS]
    report["reference"] = []
    for tag, folder in zip(SEEDS, controls):
        rec = json.loads((folder/"receipt.json").read_text())
        if rec["seed"] != tag or rec["maps"] != {k: digest(folder/f"mean_{k}samples.nii") for k in MAPS}:
            raise ValueError("Control changed")
        report["reference"].append(rec)
    report["fsl_ratio"] = report["reference"][0]["reference_s"]/report["candidate"]["seconds"]
    scores = report["scores"] = {}
    for k in MAPS:
        filename = f"mean_{k}samples.nii"
        first, second = [p/filename for p in controls]
        scores[k] = dict(fnit=compare(root/"candidate"/(filename+".gz"), first),
                         fsl_repeat=compare(second, first))
    with target.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(scores))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--reference-seed", type=int, choices=SEEDS)
    mode.add_argument("--baseline-core", type=Path)
    mode.add_argument("--report", type=Path)
    args = p.parse_args()
    root = args.out.resolve()
    if args.prepare:
        prepare(args.prepare, root)
    else:
        if json.loads((root/"inputs.json").read_text())["inputs"] != {
                k: digest(root/"roi"/k) for k in INPUTS}:
            raise ValueError("Changed crop")
        if args.reference_seed:
            reference(root, args.reference_seed)
        elif args.baseline_core:
            fit(root, args.baseline_core)
        else:
            review(root, args.report)
