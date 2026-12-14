"""Benchmark PyTorch stages separately. This program never launches a tracker."""

import os
import socket
import time
from pathlib import Path

import fnit.connectome.pipeline as p
import nibabel as nib
import numpy as np
import torch
from fnit.connectome.pipeline import (
    _gradients,
    _image,
    build_connectomes,
    estimate_sift2_weights,
    sample_streamline_mean_precise,
)
from fnit.connectome.tracking import _load_tracks
from inputs import case, load, parse, read, save, sha
from metrics import check_file, post_metrics, pre_metrics, summary

device = torch.device("cuda:0")


def setup():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(
        min(0.95, 19e9 / torch.cuda.get_device_properties(device).total_memory), device
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def tick():
    torch.cuda.synchronize(device)
    return time.perf_counter()


def timed(out, name, fn):
    print(time.strftime("%T"), name, flush=True)
    t = tick()
    result = fn()
    out[name] = tick() - t
    return result


def save_result(out, weights, sample, matrices):
    for key, value in dict(weights=weights, sample=sample).items():
        a = value.detach().cpu().numpy()
        assert np.isfinite(a).all()
        np.savetxt(out / (key + ".txt"), a)
    for key in ["count", "sift2_fbc", "mean_length", "mean_fa"]:
        a = matrices[key].detach().cpu().numpy()
        assert a.shape == (84, 84) and np.array_equal(a, a.T) and np.isfinite(a).all()
        np.savetxt(out / (key + ".csv"), a, delimiter=",")


def metadata():
    return dict(
        tensor_type="float32",
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device),
        gpu_index=os.environ.get("CUDA_VISIBLE_DEVICES", "default"),
        max_allocated_bytes=torch.cuda.max_memory_allocated(device),
        max_reserved_bytes=torch.cuda.max_memory_reserved(device),
        host=socket.gethostname(),
        pipeline_sha256=sha(Path(p.__file__)),
    )


@torch.inference_mode()
def fixed(args, i):
    R = args.output
    s = case(i)
    print(time.strftime("%T"), s)
    opts, binding = load(args, i)
    orig = R / "reference" / s
    proof = read(orig / "final.json")
    assert proof["case"] == i and proof["binding"] == sha(
        R / "bindings" / s / "binding.json"
    )
    for name in ("tracks.tck", "wm_norm.nii", "five_dwi.nii", "fa.nii"):
        assert sha(orig / name) == proof["artifacts"][name]
    out = R / "post" / s
    out.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats(device)
    steps = {}
    t = tick()
    wm, dwi_affine = _image(orig / "wm_norm.nii", device)
    five, five_affine = _image(orig / "five_dwi.nii", device)
    fa, fa_affine = _image(orig / "fa.nii", device)
    assert torch.allclose(dwi_affine, fa_affine, atol=1e-4)
    atlas, atlas_affine = _image(opts["atlas_dwi"], device)
    assert torch.equal(atlas, atlas.round())
    atlas = atlas.long()
    paths, endpoints, lengths, header = _load_tracks(orig / "tracks.tck", device)
    assert (
        len(paths) == proof["track_count"]
        and len(paths) <= int(header["total_count"]) <= proof["seeds"]
    )
    assert "10000 seeds" in (orig / "track.log").read_text()
    steps["read"] = tick() - t
    weights = timed(
        steps,
        "sift2",
        lambda: estimate_sift2_weights(
            paths,
            wm,
            dwi_affine,
            five,
            five_affine,
            step_size_mm=float(header["step_size"]),
        ),
    )
    sample = timed(
        steps, "sample", lambda: sample_streamline_mean_precise(paths, fa, dwi_affine)
    )
    matrices = timed(
        steps,
        "matrices",
        lambda: build_connectomes(
            endpoints,
            atlas,
            atlas_affine,
            weights=weights,
            lengths=lengths,
            fa=sample,
            node_count=84,
            radius=4,
        ),
    )
    timed(steps, "write", lambda: save_result(out, weights, sample, matrices))
    elapsed = tick() - t
    files = {p.name: sha(p) for p in out.iterdir() if p.suffix in (".csv", ".txt")}
    save(
        out / "final.json",
        dict(
            **metadata(),
            case=i,
            binding=proof["binding"],
            official=sha(orig / "final.json"),
            track_count=len(paths),
            seconds=elapsed,
            steps=steps,
            artifacts=files,
        ),
    )
    print("COMPLETED", s, len(paths), elapsed, steps, flush=True)


@torch.inference_mode()
def pretrack(args, i):
    R = args.output
    opts, binding = load(args, i)
    s = case(i)
    print(time.strftime("%T"), s, flush=True)
    out = R / "pre" / s
    out.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats(device)
    steps = {}
    t = tick()
    ref = nib.load(opts["dwi"])
    dwi, affine = p._image(opts["dwi"], device)
    b, g = p._gradients(opts["bvals"], opts["bvecs"], dwi.shape[-1], affine, device)
    grad = torch.cat((g.double(), b.double()[:, None]), dim=1)
    _, _, shells, _ = p.mrtrix_shell_centres(grad)
    assert shells.numel() == 4
    # Match the preparation costs in the main corrected-DWI entry point.
    b0 = p.mean_bzero(dwi=dwi, bvalues=b)
    if tuple(b0.shape) != tuple(dwi.shape[:3]):
        raise ValueError("Mean b0 is not on the DWI grid")
    mask = p._scalar_on_grid(opts["brain_mask"], ref, device, binary=True)
    response_mask = p._scalar_on_grid(opts["brain_mask"], ref, device, binary=True)
    steps["read"] = tick() - t
    fd_mask = timed(steps, "dilate", lambda: p.maskfilter_six_connected(mask, "dilate"))
    no_mask = timed(steps, "erode", lambda: p.maskfilter_six_connected(mask, "erode"))
    fa, _ = timed(
        steps, "tensor_fa", lambda: p.fit_mrtrix_dhollander_tensor(dwi, grad, mask)
    )
    seg, sa = p._image(opts["t1_segmentation"], device)
    five = timed(steps, "five", lambda: p.freesurfer_five_tissue(seg))
    gmwmi = timed(steps, "gmwmi", lambda: p.gmwmi_from_five_tissue(five))
    ta = (
        torch.linalg.inv(
            torch.as_tensor(binding["DWI_to_T1"], device=device, dtype=torch.float64)
        )
        @ sa
    )
    shells, wm, gm, csf, _ = timed(
        steps,
        "response",
        lambda: p.estimate_mrtrix_dhollander(dwi, grad, shells, response_mask),
    )
    raw = timed(
        steps,
        "fod",
        lambda: p.fit_mrtrix_msmt_csd(dwi, grad, shells, wm, gm, csf, fd_mask),
    )
    norm = timed(
        steps,
        "normalise",
        lambda: p.normalise_mrtrix_three_tissue(*raw, no_mask, affine).wm,
    )
    calc = tick() - t
    print(time.strftime("%T"), "writing outputs", flush=True)
    for k, v in dict(wm=wm, gm=gm, csf=csf).items():
        np.savetxt(out / (k + ".txt"), v.cpu().numpy())
    for k, v, ma in [
        ("fa", fa, affine),
        ("five_dwi", five, ta),
        ("gmwmi_dwi", gmwmi, ta),
        ("wm_norm", norm, affine),
        ("wm_raw", raw[0], affine),
    ]:
        if k == "fa":
            print("FA nonfinite", int((~torch.isfinite(v)).sum().item()), flush=True)
        else:
            assert torch.isfinite(v).all(), k
        nib.save(
            nib.Nifti2Image(
                v.cpu().numpy().astype(np.float32, copy=False), ma.cpu().numpy()
            ),
            out / (k + ".nii"),
        )
    elapsed = tick() - t
    steps["write"] = elapsed - calc
    files = {f.name: sha(f) for f in out.iterdir() if f.suffix in (".txt", ".nii")}
    save(
        out / "final.json",
        dict(
            **metadata(),
            case=i,
            binding=sha(R / "bindings" / s / "binding.json"),
            shells=shells.cpu().tolist(),
            seconds=elapsed,
            compute_seconds=calc,
            steps=steps,
            artifacts=files,
        ),
    )
    print("COMPLETED", s, elapsed, steps, flush=True)


def check(args, i):
    R = args.output
    pre, ref, post = (R / k / case(i) for k in ("pre", "reference", "post"))
    inp, b = load(args, i)
    info = read(ref / "final.json")
    assert info["binding"] == sha(R / "bindings" / case(i) / "binding.json")
    assert info["input_files"] == b["files"]
    check_file(ref / "gradients.log", info["scheme"])
    check_file(ref / "commands.json", info["artifacts"]["commands.json"])
    cmds = read(ref / "commands.json")
    assert all(c["returncode"] == 0 for c in cmds.values())
    assert "-fslgrad" in cmds["gradients"]["argv"] and "-grad" in cmds["fod"]["argv"]
    assert info["gradient_delta"] < 1.0e-8
    dwi = nib.load(inp["dwi"])
    bvals, ras = _gradients(
        inp["bvals"],
        inp["bvecs"],
        dwi.shape[-1],
        torch.tensor(dwi.affine),
        torch.device("cpu"),
    )
    actual = np.loadtxt(ref / "gradients.log")
    assert actual.shape == (117, 4)
    delta = float(np.max(np.abs(torch.cat((ras, bvals[:, None]), 1).numpy() - actual)))
    assert delta < 1e-8
    result = dict(
        case=i,
        gradient_max_abs=delta,
        gradient_header_max_abs=info["gradient_delta"],
        input_overlap=float(b["overlap"]),
        pre=pre_metrics(pre, ref, inp["brain_mask"]),
        reference_seconds=info["seconds"],
        reference_tracking_seconds=info["steps"]["track"],
        reference_tracks=info["track_count"],
    )
    assert "10000 seeds" in (ref / "track.log").read_text()
    result["post"] = post_metrics(post, ref)
    return result


def report(rows):
    n = len(rows)
    assert n == len({r["case"] for r in rows})
    posts = [r["post"] for r in rows if "post" in r]
    return dict(
        protocol="Corrected DWI and shared 84-node atlas. Paired pre-tracking and fixed-TCK post-tracking. No FNIT tracking.",
        official="MRtrix3 CPU, 2 threads (1 for tckgen), 10000 attempts, RNG seed 0",
        candidate="FNIT PyTorch on one NVIDIA GPU, float32/TF32 with native float64 solvers",
        pre_n=n,
        post_n=len(posts),
        fnit_end_to_end_n=0,
        median_pre=summary([r["pre"] for r in rows]) if n else None,
        median_post=summary(posts) if posts else None,
        median_reference_seconds=(
            float(np.median([r["reference_seconds"] for r in rows])) if n else None
        ),
        median_reference_tracking_seconds=(
            float(np.median([r["reference_tracking_seconds"] for r in rows]))
            if n
            else None
        ),
        measured=rows,
    )


if __name__ == "__main__":
    args = parse()
    if args.task == "score":
        rows = [check(args, i) for i in args.cases]
        save(args.output / "results.json", report(rows))
    else:
        setup()
        run = pretrack if args.task == "pre" else fixed
        for i in args.cases:
            run(args, i)
            torch.cuda.empty_cache()
