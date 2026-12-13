"""Larger real-data pairs. Imported only by the validation entry point."""

import argparse
import gc
import json
import socket
import traceback
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
from validation.standard import registration, run
from validation.standard.anatomy import digest
from validation.standard.inputs import prepare
from validation.standard.metrics import compare
from validation.standard.prepare_data import SUBJECTS, verify_subject


def motion(inputs, folder, device, record):
    image = nib.load(inputs["bold"])
    if image.ndim != 4 or image.shape[3] != 184:
        raise ValueError("Expected the complete 184-frame BOLD acquisition")
    record.update(frames=184, stages=3, input_sha256=digest(inputs["bold"]))
    return registration.build(
        "FNIT_mcflirt", dict(inputs, bold_short=inputs["bold"]), folder, device
    )


def tracks(inputs, folder, device, record, posterior):
    from fnit import FNIT_probtrackx2

    case = posterior / record["subject"]
    samples = case / "fnit"
    fit = json.loads((samples / "receipt.json").read_text())
    manifest = json.loads((case / "inputs.json").read_text())
    if (
        fit["input_sha256"] != digest(case / "inputs.json")
        or manifest["source"]["dwi"] != digest(inputs["dwi"])
        or manifest["method"] != "synthstrip_b0"
        or fit["config"]["nfibres"] != 2
    ):
        raise ValueError("Different DWI, posterior or mask protocol")
    mask = samples / "nodif_brain_mask.nii.gz"
    partials = sorted(samples.glob("merged_*samples.nii.gz"))
    expected = {
        f"merged_{key}{fiber}samples.nii.gz" for key in ["th", "ph", "f"] for fiber in (1, 2)
    }
    if {p.name for p in partials} != expected:
        raise ValueError("Expected two complete posterior fibres")
    hashes = {p.name: digest(p) for p in [mask, *partials]}
    if any(fit["outputs"][k] != h for k, h in hashes.items()):
        raise ValueError("Changed mask or posterior sample")
    image = nib.load(mask)
    values = np.asanyarray(image.dataobj)
    dwi = nib.load(inputs["dwi"])
    if image.shape != dwi.shape[:3] or not np.allclose(image.affine, dwi.affine, rtol=0, atol=1e-4):
        raise ValueError("DWI and mask geometry mismatch")
    data = np.zeros(image.shape, dtype=np.uint8)
    data[tuple(slice(n // 2 - 1, n // 2 + 1) for n in image.shape)] = 1
    if (values[data > 0] <= 0).any():
        raise ValueError("Seed outside brain")
    seed = folder / "seed.nii.gz"
    nib.save(nib.Nifti1Image(data, image.affine), seed)
    record.update(
        input_sha256=hashes,
        signal_sha256=manifest["source"]["dwi"],
        mask_voxels=int((values > 0).sum()),
        seeds=8,
        nsamples=5000,
        nsteps=2000,
        seed_sha256=digest(seed),
        fit_receipt=digest(samples / "receipt.json"),
    )
    native, test = folder / "native", folder / "fnit"
    argv = [
        "probtrackx2_gpu",
        "-s",
        samples / "merged",
        "-m",
        mask,
        "-x",
        seed,
        f"--dir={native}",
        "--forcedir",
        "--opd",
        "-P",
        "5000",
        "-S",
        "2000",
        "--steplength=0.5",
        "--cthr=0.2",
        "--fibthresh=0.01",
        "--rseed=12345",
    ]

    def candidate():
        model = FNIT_probtrackx2(
            device=device,
            nsamples=5000,
            nsteps=2000,
            steplength=0.5,
            cthr=0.2,
            fibthresh=0.01,
            seed=12345,
        )
        return model.run(samples, test, seed=seed, mask=mask, overwrite=False)

    paths = test / "fdt_paths.nii.gz", native / "fdt_paths.nii"
    return (
        argv,
        candidate,
        [("density", *paths, "image"), ("masked_density", *paths, "image", mask)],
    )


def build(args, inputs, folder, record):
    if args.task == "mcflirt":
        return motion(inputs, folder, args.device, record)
    if args.task == "probtrackx2":
        return tracks(inputs, folder, args.device, record, args.posterior)
    if args.task == "mmorf":
        from .mmorf_native import native_pair

        return native_pair(inputs, folder, args.device, record, args.threads)
    raise ValueError(args.task)


def single(args, folder, subject, record):
    verify_subject(args.data, subject)
    inputs = prepare(args.data, args.inputs, subject)
    record["inputs_receipt"] = digest(args.inputs / subject / "inputs.json")
    start = perf_counter()
    reference_device = args.device if args.task in ("mmorf", "probtrackx2") else None
    with run.gpu_slot(reference_device, args.lock):
        argv, candidate, pairs = build(args, inputs, folder, record)
    if reference_device:
        record["gpu_uuid"] = str(torch.cuda.get_device_properties(args.device).uuid)
    record["setup_s"] = perf_counter() - start
    for side in record["order"]:
        record["stage"] = side
        if side == "reference":
            with run.gpu_slot(reference_device, args.lock):
                record["reference_s"] = run.external(
                    argv, folder, record, record["function"], args.timeout
                )
        else:
            with run.gpu_slot(args.device, args.lock):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(args.device)
                record["fnit_s"], result = run.timed(candidate, args.device)
                record["allocated"] = torch.cuda.max_memory_allocated(args.device)
                record["reserved"] = torch.cuda.max_memory_reserved(args.device)
                if not 0 < record["allocated"] <= 20_000_000_000:
                    raise ValueError("Empty or over-budget CUDA allocation")
                del result
    record["stage"] = "score"
    record["metrics"] = {}
    for key, a, b, kind, *mask in pairs:
        if Path(a).samefile(b):
            raise ValueError("Output files are not independent")
        score = compare(a, b, kind, *mask)
        score.update(
            kind=kind,
            candidate_sha256=digest(a),
            reference_sha256=digest(b),
            candidate_file=str(a.relative_to(folder)),
            reference_file=str(b.relative_to(folder)),
        )
        record["metrics"][key] = score
    if args.task == "probtrackx2":
        record["waytotal"] = {
            label: float((folder / label / "waytotal").read_text().strip())
            for label in ("native", "fnit")
        }
    record.update(stage="complete", status="paired", ratio=record["reference_s"] / record["fnit_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["mcflirt", "probtrackx2", "mmorf"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--posterior", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--subject", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.task == "probtrackx2" and not args.posterior:
        parser.error("supply --posterior")
    if len(set(args.subject)) != len(args.subject) or not args.device.startswith("cuda"):
        parser.error("use unique subjects and a CUDA device")
    for k in ("data", "inputs", "out", "posterior"):
        if getattr(args, k):
            setattr(args, k, getattr(args, k).resolve())
    args.out.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / props.total_memory), args.device)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    record = dict(
        **run.provenance(),
        gpu=props.name,
        torch=torch.__version__,
        host=socket.gethostname(),
        task=args.task,
        threads=args.threads,
        subjects=args.subject,
        script=digest(__file__),
        modules={Path(m.__file__).name: digest(m.__file__) for m in (registration, run)},
    )
    if args.task == "mmorf":
        record.update(mmorf_adapter=digest(Path(__file__).with_name("mmorf_native.py")))
    run.write(args.out / "environment.json", record)
    done = []
    for subject in args.subject:
        folder = args.out / subject
        folder.mkdir()
        order = ["reference", "fnit"][:: (-1 if SUBJECTS.index(subject) % 2 else 1)]
        row = dict(
            subject=subject,
            function="FNIT_" + args.task,
            order=order,
            device=args.device,
            stage="prepare",
        )
        try:
            single(args, folder, subject, row)
        except Exception as e:
            row.update(status="failed", reason=str(e))
            (folder / "error.txt").write_text(traceback.format_exc())
        run.write(folder / "record.json", row)
        done.append(row)
        run.write(args.out / "summary.json", run.summarize(done))
        print(
            subject,
            row["status"],
            row.get("fnit_s"),
            row.get("reference_s"),
            row.get("reason"),
            flush=True,
        )
        if row["status"] == "failed" and len(done) == 1:
            break
        gc.collect()
    return int(len(done) != len(args.subject) or not all(x["status"] == "paired" for x in done))


if __name__ == "__main__":
    raise SystemExit(main())
