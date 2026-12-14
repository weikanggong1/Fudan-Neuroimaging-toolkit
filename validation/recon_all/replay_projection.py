"""Independent, chained CUDA mri_surf2volseg validation on one conformed FreeSurfer subject."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import time

import nibabel as nib
import numpy as np

HEMIS = ("lh", "rh")
BASES = {"aparc": (1000, 2000), "aparc.a2009s": (11100, 12100), "aparc.DKTatlas": (1000, 2000)}
PRE = "aseg.presurf.hypos.mgz"
STEPS = {"aseg.mgz": (PRE, "--fix-presurf-with-ribbon", None),
         **{a + "+aseg.mgz": ("aseg.mgz", "--label-cortex", a) for a in BASES},
         "wmparc.mgz": ("aparc+aseg.mgz", "--label-wm", "aparc")}
TKR = np.array([[-1, 0, 0, 128], [0, 0, 1, -128], [0, -1, 0, 128], [0, 0, 0, 1]])



def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def inputs(root):
    # Deliberately no directory scan, no official output files, no reference log.
    files = ["mri/" + PRE, "mri/ribbon.mgz"]
    for h in HEMIS:
        files.extend([f"surf/{h}.white", f"surf/{h}.pial", f"label/{h}.cortex.label"])
        files.extend(f"label/{h}.{a}.annot" for a in BASES)
    return {name: sha(root/name) for name in files}


def read_image(path):
    image = nib.load(path)
    require(image.shape == (256, 256, 256) and np.array_equal(image.header.get_vox2ras_tkr(), TKR),
            "expected conformed 256^3 1 mm tkReg geometry")
    return image


def geometry(root, atlas, device):
    import torch
    fs = nib.freesurfer
    white, pial, triangles, masks, annotations = [], [], [], [], []
    for h in HEMIS:
        w, f = fs.read_geometry(str(root/f"surf/{h}.white"))
        p, g = fs.read_geometry(str(root/f"surf/{h}.pial"))
        require(w.shape == p.shape and np.array_equal(f, g), "white/pial topology mismatch")
        require(np.isfinite(w).all() and np.isfinite(p).all() and f.min() >= 0 and f.max() < len(w),
                "invalid surface")
        selected = fs.read_label(str(root/f"label/{h}.cortex.label"))
        require(selected.size and selected.min() >= 0 and selected.max() < len(w), "cortex IDs")
        mask = np.zeros(len(w), dtype=bool)
        mask[selected] = True
        masks.append(torch.as_tensor(mask, device=device))
        white.append(torch.as_tensor(w.astype(np.float32), device=device))
        pial.append(torch.as_tensor(p.astype(np.float32), device=device))
        triangles.append(torch.as_tensor(f.astype(np.int64), device=device))
        if atlas:
            ids, _, _ = fs.read_annot(str(root/f"label/{h}.{atlas}.annot"))
            require(ids.shape == (len(w),), "annotation vertex count")
            annotations.append(torch.as_tensor(ids.astype(np.int64), device=device))
    return white, pial, triangles, masks, annotations


def gpu(root, out, device):
    import torch
    from fnit.recon_all import mesh_fusion_gpu as fusion, mesh_wm_labels_gpu as wm
    from fnit.recon_all import mesh_hypos_gpu, surface_thickness_gpu, mgh_compat

    modules = [fusion, wm, mesh_hypos_gpu, surface_thickness_gpu, mgh_compat]
    target = torch.device(device)
    require(target.type == "cuda" and target.index is not None, "require cuda:N")
    torch.cuda.set_device(target)
    props = torch.cuda.get_device_properties(target)
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory), target)
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats(target)
    source = inputs(root)
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        for output, (upstream, mode, atlas) in STEPS.items():
            # After the first stage, ALWAYS consume this run's own segmentation.
            src = root/"mri"/PRE if upstream == PRE else out/upstream
            torch.cuda.synchronize(target)
            t = time.perf_counter()
            image = read_image(src)
            seg = torch.as_tensor(mgh_compat.int32_labels(image.dataobj), device=target)
            white, pial, faces, cortex, annotation = geometry(root, atlas, target)
            if mode == "--fix-presurf-with-ribbon":
                ribbon = read_image(root/"mri/ribbon.mgz")
                require(np.allclose(image.affine, ribbon.affine, rtol=0, atol=1e-4), "ribbon grid")
                band = torch.as_tensor(mgh_compat.int32_labels(ribbon.dataobj), device=target)
                values, _ = fusion.fix_presurf(seg, band, white, pial, cortex, with_hypos=True)
            elif mode == "--label-cortex":
                values, _ = fusion.label_cortex(seg, white, pial, faces, annotation,
                                                cortex_masks=cortex, bases=BASES[atlas])
            else:
                values = wm.label_wm(seg, white, faces, annotation, cortex_masks=cortex)
            mgh_compat.save_label_mgh(src, out/output, values.cpu().numpy())
            torch.cuda.synchronize(target)
            seconds = time.perf_counter() - t
            results[output] = dict(seconds=seconds, sha256=sha(out/output), input_sha256=sha(src))
            print(output, seconds, flush=True)
    require(inputs(root) == source, "source changed")
    write(out/"candidate.json", dict(
        subject=root.name, host=socket.gethostname(), gpu=props.name, stages=results, inputs=source,
        driver=sha(__file__), modules={Path(m.__file__).name: sha(m.__file__) for m in modules},
        peak_allocated_bytes=torch.cuda.max_memory_allocated(target),
        vertices=[len(t) for t in white], faces=[len(t) for t in faces],
        scope="Five chained stages, per-call I/O, synchronization and first JIT; excludes hashes and process start"))


def reference_times(log):
    times = {}
    pending = None
    for line in log.read_text(errors="replace").splitlines():
        stripped = line.strip()
        if stripped.startswith("mri_surf2volseg ") and "--o " in stripped:
            argv = shlex.split(stripped)
            def arg(flag):
                return argv[argv.index(flag) + 1]
            name = Path(arg("--o")).name
            if name not in STEPS:
                continue
            upstream, mode, atlas = STEPS[name]
            require(pending is None and name not in times and mode in argv
                    and Path(arg("--i")).name == upstream and arg("--threads") == "4", "reference command")
            if not atlas:
                require(Path(arg(mode)).name == "ribbon.mgz", "reference ribbon")
            for i, h in enumerate(HEMIS):
                for flag, suffix in (("white", "white"), ("pial", "pial"), ("cortex-mask", "cortex.label")):
                    require(Path(arg(f"--{h}-{flag}")).name == h + "." + suffix, "reference geometry")
                if atlas:
                    key = f"--{h}-annot"
                    bases = (3000, 4000) if mode == "--label-wm" else BASES[atlas]
                    require(Path(arg(key)).name == f"{h}.{atlas}.annot"
                            and int(argv[argv.index(key) + 2]) == bases[i], "atlas or label offsets")
            pending = name
        elif stripped.startswith("@#@FSTIME") and "mri_surf2volseg" in stripped:
            fields = stripped.split()
            require(pending is not None, "unbound FSTIME")
            seconds = float(fields[fields.index("e") + 1])
            require(np.isfinite(seconds) and seconds > 0, "invalid reference time")
            times[pending] = seconds
            pending = None
    require(set(times) == set(STEPS) and pending is None, "missing FSTIME")
    return times


def score(root, out):
    info = json.loads((out/"candidate.json").read_text())
    require(info["subject"] == root.name and info["inputs"] == inputs(root)
            and info["driver"] == sha(__file__) and info["host"] == socket.gethostname(), "mixed receipts")
    import fnit.recon_all as package
    folder = Path(package.__file__).resolve().parent
    for name in info["modules"]:
        require(info["modules"][name] == sha(folder/name), "changed GPU projection module")
    log = root/"scripts/recon-all.log"
    times = reference_times(log)
    rows = {}
    for name, (upstream, mode, _) in STEPS.items():
        pred, ref = out/name, root/"mri"/name
        stage = info["stages"][name]
        before = root/"mri"/PRE if upstream == PRE else out/upstream
        require(not pred.samefile(ref) and sha(pred) == stage["sha256"]
                and sha(before) == stage["input_sha256"], "changed or shared outputs")
        a, b = read_image(pred), read_image(ref)
        require(a.get_data_dtype() == b.get_data_dtype() == np.dtype(">i4")
                and np.allclose(a.affine, b.affine, rtol=0, atol=1e-4), "MGH dtype/geometry")
        x, y = np.asarray(a.dataobj).astype(np.int32), np.asarray(b.dataobj).astype(np.int32)
        require(min(x.min(), y.min()) >= 0 and max(x.max(), y.max()) < 65536, "label range")
        equal = x == y
        size = int(max(x.max(), y.max())) + 1
        total = np.bincount(x.ravel(), minlength=size) + np.bincount(y.ravel(), minlength=size)
        hits = np.bincount(y[equal], minlength=size)
        ids = np.flatnonzero(total[1:]) + 1
        dice = 2. * hits[ids] / total[ids]
        seconds = stage["seconds"]
        require(seconds > 0 and np.isfinite(seconds) and len(ids), "invalid result")
        rows[name] = dict(operation=mode, voxels=int(x.size), different=int((~equal).sum()),
                          same_values=bool(equal.all()), dtype=str(a.get_data_dtype()), verified_geometry=True,
                          labels=len(ids), dice_macro=float(dice.mean()), dice_min=float(dice.min()),
                          upstream_equal=upstream == PRE or rows[upstream]["same_values"],
                          official_seconds=times[name], fnit_seconds=seconds, speedup=times[name]/seconds,
                          official_sha256=sha(ref), candidate_sha256=stage["sha256"])
        print(name, rows[name]["different"], rows[name]["dice_macro"], flush=True)
    ref_s, gpu_s = sum(times.values()), sum(r["fnit_seconds"] for r in rows.values())
    write(out/"paired.json", dict(subject=root.name, stages=rows, reference_log_sha256=sha(log),
          candidate_receipt=sha(out/"candidate.json"), official_seconds=ref_s, fnit_seconds=gpu_s,
          ratio_of_stage_sums=ref_s/gpu_s, same_values=all(r["same_values"] for r in rows.values()),
          scope="Sequential same-source projection; downstream stages use only their own preceding output"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gpu", "score"))
    parser.add_argument("--subject", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root, out = args.subject.resolve(strict=True), args.out.resolve()
    require(not root.is_relative_to(out) and not out.is_relative_to(root), "isolate candidate directory")
    if args.mode == "gpu":
        gpu(root, out, args.device)
    else:
        score(root, out)
