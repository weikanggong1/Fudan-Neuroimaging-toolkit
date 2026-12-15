"""Fresh single-H200 full-volume and continuous CIFTI clocks, provided FS only."""
from datetime import datetime
from functools import wraps
from pathlib import Path
import argparse
import hashlib
import json
import os
import socket
import sys
import time

import nibabel as nib
import numpy as np
import torch
import fnit
from fnit.fmri import assets_setup, end_to_end
from validation.standard.prepare_data import SUBJECTS, verify_subject

REVISION = "aea578c4ca101acc8b760c424dc2e8d07432b7c3"
SOURCE = "407f6e1585af7089db513502251f8acb1d9bca8e95511e041a093d6f5c461a90"


def now():
    return datetime.now().astimezone().isoformat()


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def check_assets(pkg, hcp, template, mask, weights, wb, extension_sha):
    result = {}
    items = read(pkg / "_release_asset_catalog.json")["assets"]
    for path in (template, mask, weights):
        entry, = [x for x in items if x["name"] in (path.name, "templateflow--fmriprep--" + path.name)]
        check(path.stat().st_size == entry["size"] and sha(path) == entry["sha256"], path.name)
        result[path.name] = entry["sha256"]
    for name, digest in assets_setup.ASSETS + assets_setup.FMRIPREP_ASSETS:
        path = hcp / name
        check(sha(path) == digest, name)
        result[name] = digest
    if extension_sha is None:
        # Only used with the pinned 2026-12-14 historical Python source.
        from fnit.msm import _fastpd_native as extension
        extension_sha = "001774eeaba415077e7b5f649a921bdfa631981063138e19140dc2057fc88616"
    else:
        from fnit.msm import _fusion_native as extension
    for p, digest in [(wb, "f32dd301318a9ae54fb7fdb2d9503250669f5ed26e53b34872bb32a8b8a02328"),
                      (Path(extension.__file__), extension_sha)]:
        check(sha(p) == digest, p.name)
        result[p.name] = digest
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subject", choices=SUBJECTS, required=True)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--revision", help="Candidate Git revision")
    ap.add_argument("--source-sha256", help="Expected Python runtime tree digest")
    ap.add_argument("--extension-sha256", help="Expected FNIT fusion shared object digest")
    args = ap.parse_args()
    frozen = (args.revision, args.source_sha256, args.extension_sha256)
    if any(value is not None for value in frozen) and not all(frozen):
        ap.error("Supply revision, source and extension identities together")
    revision, source_sha = args.revision or REVISION, args.source_sha256 or SOURCE
    root = args.root.resolve()
    sub = args.subject
    data = root / "data/standard_v1"
    exp = root / "runs/expanded_1213"
    surfaces = exp / "surfaces" / sub
    hcp = exp / "hcp"
    wb = root / "workspaces/expanded_1213/wb/bin/wb_command"
    weights = root / "assets/standard_v1/synthstrip.1.pt"
    template = exp / "tpl/tpl-MNI152NLin6Asym_res-02_T1w.nii.gz"
    mask = exp / "tpl/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz"
    pkg = Path(fnit.__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(pkg.rglob("*.py")):
        h.update(str(p.relative_to(pkg)).encode()+b"\0"+sha(p).encode())
    check(h.hexdigest() == source_sha, "runtime tree mismatch")
    assets = check_assets(pkg, hcp, template, mask, weights, wb, args.extension_sha256)
    verify_subject(data, sub)
    source = data / sub / "ses-test"
    bold, = (source / "func").glob("*_task-fingerfootlips_bold.nii.gz")
    t1, = (source / "anat").glob("*_T1w.nii.gz")
    inputs = {p.name: sha(p) for p in (t1, bold, bold.with_suffix("").with_suffix(".json"))}
    check(inputs == read(exp / "volume" / sub / "candidate.json")["inputs"], "BIDS mismatch")
    saved = read(root / "runs/msmref2301/v2/surface" / sub / "reference.json")["inputs"]
    geom_files = [surfaces / "mri/orig.mgz", surfaces / "mri/orig/001.mgz"]
    geom_files += [surfaces / "surf" / f"{side}.{k}" for side in ("lh", "rh")
                   for k in ("graymid", "white", "pial", "sphere", "sphere.reg", "sulc", "thickness")]
    geom = {p.name: sha(p) for p in geom_files}
    for key in geom.keys() - {"001.mgz"}:
        check(geom[key] == saved[key], key)
    check(nib.load(bold).shape == (64, 64, 30, 184), "bold shape")
    print("verified", sub, now(), flush=True)
    if args.preflight_only:
        return
    out = args.out.resolve() / sub
    out.mkdir(parents=True, exist_ok=False)
    check(torch.cuda.device_count() == 1, "one visible GPU required")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    check("H200" in props.name, "wrong GPU")
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / props.total_memory), dev)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    env = dict(revision=revision, source_sha256=source_sha, driver_sha256=sha(__file__), subject=sub,
               pid=os.getpid(), host=socket.gethostname(), gpu=props.name, uuid=str(props.uuid),
               torch=torch.__version__, tf32=True, memory_limit=20_000_000_000, inputs=inputs,
               geometry=geom, assets=assets, omp=os.environ["OMP_NUM_THREADS"], cpu_set=sorted(os.sched_getaffinity(0)))
    write(out / "environment.json", env)
    seen = []

    def guard(event, args):
        if event == "subprocess.Popen":
            tool = Path(os.fsdecode(args[0])).name
            check(tool not in {"recon-all", "recon_all", "mris_expand", "mri_convert"}, "unexpected FS call")
            seen.append(tool)

    sys.addaudithook(guard)
    timer = {}
    captured = []
    actual = end_to_end.fMRIVolume_pipeline

    @wraps(actual)
    def timed(*a, **kw):
        check(not captured, "duplicate volume call")
        torch.cuda.synchronize()
        timer["volume_start"] = now()
        print("volume_start", timer["volume_start"], flush=True)
        t = time.perf_counter()
        result = actual(*a, **kw)
        torch.cuda.synchronize()
        timer["volume_seconds"] = time.perf_counter() - t
        timer["volume_end"] = now()
        timer["volume_peak"] = torch.cuda.max_memory_allocated()
        captured.append(result)
        print("volume_end", timer["volume_end"], timer["volume_seconds"], flush=True)
        write(out / "volume_clock.json", dict(timer, stages=result.timing_seconds))
        return result

    end_to_end.fMRIVolume_pipeline = timed
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    timer["full_start"] = now()
    start = time.perf_counter()
    result = fnit.FNIT_fMRISurface_pipeline(
        bids_root=data, derivatives_root=out / "derivatives", subject=sub[4:], session="test",
        task="fingerfootlips", hcp_assets_dir=hcp, recon_all=surfaces, recon_all_backend="provided",
        device="cuda:0", wb_command=wb, parallel=True, cpu_threads=2, signal="preproc",
        msm_config=hcp / "MSMConfig/MSMSulcStrainFinalconf", msmsulc_qc_policy="report",
        auto_volume=True, volume_options=dict(mni_template=template, mni_brain_mask=mask,
            registration_backend="fnirt", synthstrip_weights=weights, ica_n_components=10,
            slice_timing=False, reuse_anatomical=False))
    torch.cuda.synchronize()
    timer["full_seconds"] = time.perf_counter() - start
    timer["full_end"] = now()
    timer["full_peak"] = torch.cuda.max_memory_allocated()
    timer["full_reserved"] = torch.cuda.max_memory_reserved()
    print("full_end", timer["full_end"], timer["full_seconds"], flush=True)
    write(out / "full_clock.json", dict(timer, stages=result.timing_seconds))
    check(0 < timer["full_peak"] <= 20_000_000_000, "memory exceeded")
    check(result.volume_executed and len(captured) == 1, "expected one volume")
    vol = captured[0]
    qc = read(result.qc_report)
    recon = qc["Reconstruction"]
    check(recon["request"]["backend"] == "provided" and recon["commands"] == [], "unexpected anatomy")
    check(qc["VolumePrerequisite"]["InitialState"] == "missing", "unexpected reuse")
    check(geom == {p.name: sha(p) for p in geom_files}, "geometry changed")
    c = nib.load(result.dtseries)
    check(c.shape == (184,91282) and np.isfinite(c.dataobj).all() and c.header.get_axis(0).step == 2.5, "CIFTI")
    for p in [result.left, result.right]:
        arr = nib.load(p).darrays
        check(len(arr) == 184 and all(x.data.shape == (32492,) and np.isfinite(x.data).all() for x in arr), "GIFTI")
    paths = {key: Path(getattr(vol, key)) for key in
             ("clean_native", "clean_mni", "preproc_t1w", "preproc_mni", "mask_mni", "motion_pull",
              "mni_pull", "bbr_matrix", "t1_brain", "bold_reference")}
    for key in ("clean_native", "clean_mni", "preproc_t1w", "preproc_mni"):
        im = nib.load(paths[key])
        check(im.shape[-1] == 184 and np.isclose(im.header.get_zooms()[3], 2.5), key)
        if key.endswith("_mni"):
            check(im.shape[:3] == nib.load(template).shape and np.allclose(im.affine, nib.load(template).affine), key)
        arr = im.get_fdata(dtype=np.float32)
        check(np.isfinite(arr).all() and arr.any(), key)
        del arr
    paths.update({k: Path(getattr(result,k)) for k in ("dtseries", "metadata", "left", "right", "qc_report")})
    write(out / "candidate.json", dict(env, **timer, stages=result.timing_seconds, volume_stages=vol.timing_seconds,
          observed_exec_names=sorted(set(seen)), orientation=qc["OrientationQC"]["all_stages"],
          reconstruction="provided", outputs={k:sha(p) for k,p in paths.items()},
          paths={k:str(p.relative_to(out)) for k,p in paths.items()}, validated_at=now()))
    print("complete", sub, now(), flush=True)


if __name__ == "__main__":
    main()
