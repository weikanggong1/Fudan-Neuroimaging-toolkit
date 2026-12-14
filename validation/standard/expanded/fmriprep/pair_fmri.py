"""Score one immutable, matched ds000114 run. Never invoke imaging pipelines."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time

import nibabel as nib
import numpy as np

if __package__:
    from .fmri_metrics import require, read_json, stats
    from .official_reference import reference_acceptance
else:
    from fmri_metrics import require, read_json, stats
    from official_reference import reference_acceptance


REVISION = "aea578c4ca101acc8b760c424dc2e8d07432b7c3"
PYTREE = "407f6e1585af7089db513502251f8acb1d9bca8e95511e041a093d6f5c461a90"
DRIVER = "64c5b2026e53b57a0e8c0ec0268a56a2344a149eed8868c1005e9e23f5209aa6"
IMAGE = "nipreps/fmriprep:25.2.4"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def one(directory, pattern):
    paths = sorted(directory.glob(pattern))
    require(len(paths) == 1, f"Expected one output for {pattern}, got {len(paths)}")
    return paths[0]


def grid(a, b):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-4, rtol=0)


def image(path):
    m = nib.load(path)
    require(m.ndim == 4 and m.shape[-1] == 184 and np.isclose(m.header.get_zooms()[3], 2.5), "TR or frames")
    return nib.as_closest_canonical(m)


def mask_for(path, like):
    img = nib.as_closest_canonical(nib.load(path))
    require(grid(img, like) and img.ndim == 3, "mask physical grid")
    mask = np.asanyarray(img.dataobj)
    require(np.isfinite(mask).all() and (mask > 0).any(), "missing or invalid mask")
    return mask > 0


def volume(candidate, reference, fixed, original):
    a, b = image(candidate), image(reference)
    require(grid(a, b), "MNI mismatch")
    x, y = np.asarray(a.dataobj), np.asarray(b.dataobj)
    require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite MNI values")
    result = {}
    for name, path in [("template_2mm", fixed), ("reference_bold", original)]:
        if path is None:
            continue
        mask = mask_for(path, a)
        if name == "template_2mm":
            require(mask.sum() == 228483, "unexpected fixed brain mask")
        result[name] = stats(x[mask].astype(float), y[mask].astype(float))
    return result


def ordered_cifti(candidate, reference):
    a, b = nib.load(candidate), nib.load(reference)
    require(a.shape == b.shape == (184, 91282), "CIFTI dimensions")
    time_a, time_b = [q.header.get_axis(0) for q in (a, b)]
    require(time_a == time_b and time_a.unit == "SECOND" and time_a.start == 0
            and time_a.step == 2.5, "CIFTI time axis")
    left, right = [q.header.get_axis(1) for q in (a, b)]
    require(left.nvertices == right.nvertices and left.volume_shape == right.volume_shape
            and np.allclose(left.affine, right.affine, atol=1e-5, rtol=0), "CIFTI physical grid")
    require(len(set(left.name)) == 21 and left.volume_mask.sum() == 31870, "CIFTI structure counts")

    def keys(axis):
        labels = [(str(k), int(v), *map(int, u)) for k, v, u in zip(axis.name, axis.vertex, axis.voxel)]
        table = dict(zip(labels, range(len(labels))))
        require(len(table) == len(labels), "duplicate CIFTI locations")
        return table

    ka, kb = keys(left), keys(right)
    require(ka.keys() == kb.keys(), "different CIFTI structures or brain locations")
    order = np.asarray([kb[k] for k in ka])
    x, y = np.asarray(a.dataobj).T.astype(float), np.asarray(b.dataobj).T[order].astype(float)
    return dict(reordered=int((order != np.arange(len(order))).sum()), all_91k=stats(x, y),
                cortex=stats(x[left.surface_mask], y[left.surface_mask]),
                subcortex=stats(x[left.volume_mask], y[left.volume_mask]),
                regions={str(k): stats(x[left.name == k], y[left.name == k]) for k in np.unique(left.name)})


def candidate_qc(directory, candidate):
    """Keep per-hemisphere counts, including warnings, without copying machine paths."""
    path = (directory / candidate["paths"]["qc_report"]).resolve()
    require(path.is_relative_to(directory.resolve()), "QC path")
    qc = read_json(path, candidate["outputs"]["qc_report"])
    require(qc["Reconstruction"]["commands"] == [] and
            qc["Reconstruction"]["request"]["backend"] == "provided", "anatomical commands")
    require(qc["OrientationQC"]["all_stages"] == candidate["orientation"], "orientation mismatch")
    require(qc["VolumePrerequisite"]["InitialState"] == "missing", "cached volume")
    # The runtime may compile a missing Triton launcher on its first use.
    allowed = {"file", "gcc", "ldconfig", "ptxas", "wb_command"}
    tools = set(candidate["observed_exec_names"])
    require("wb_command" in tools and tools <= allowed, "unexpected executables")
    fields = ("absolute_folded_input_faces", "absolute_folded_solver_faces", "absolute_folded_output_faces",
              "new_relative_folded_output_faces", "minimum_absolute_output_orientation_ratio", "orientation_qc")
    hemi = {k: {field: qc["MSM"]["Report"][k][field] for field in fields} for k in ("L", "R")}
    stages = qc["TimingSeconds"]
    require(all(f"{s}_{n}" in stages for s in ("L", "R")
                for n in ("ribbon", "dilate", "native_mask", "resample", "atlas_mask")), "Workbench stages")
    return dict(orientation=qc["OrientationQC"], hemispheres=hemi, exec_names=sorted(tools),
                timing_seconds=stages, qc_sha256=candidate["outputs"]["qc_report"])


def check_pair(root, sub, sequence, tag):
    require(re.fullmatch(r"sub-(?:0[1-9]|10)", sub), "not a standard case")
    require(re.fullmatch(r"sequence[1-9][0-9]*", sequence), "invalid candidate group")
    require(re.fullmatch(r"ref" + sub[-2:] + r"[a-z0-9_-]*", tag), "invalid reference tag")
    base = root / "runs/finish2226"
    ref_path, fnit_path = base / "fprep" / tag, base / "fmri" / sequence / sub
    log_dir = root / "logs/finish2226/fmri"
    require((log_dir / f"{sequence}-{sub}.exit").read_text().strip() == "0", "candidate did not exit 0")
    records = {"candidate_receipt": fnit_path / "candidate.json", "reference_receipt": ref_path / "receipt.json",
               "reference_launch": ref_path / "running.json", "reference_inputs": ref_path / "checked.json"}
    hashes = {k: digest(p) for k, p in records.items()}
    candidate = read_json(records["candidate_receipt"], hashes["candidate_receipt"])
    ref = read_json(records["reference_receipt"], hashes["reference_receipt"])
    acceptance = reference_acceptance(root, sub, tag, ref)
    require(acceptance["accepted"], "reference rejected: " + ",".join(acceptance["reasons"]))
    launch = read_json(records["reference_launch"], hashes["reference_launch"])
    checked = read_json(records["reference_inputs"], hashes["reference_inputs"])
    require(candidate["subject"] == ref["subject"] == sub and ref["returncode"] == 0, "reference mismatch")
    require(candidate["revision"] == REVISION and candidate["source_sha256"] == PYTREE
            and candidate["driver_sha256"] == DRIVER and candidate["tf32"] is True, "candidate revision")
    require(launch["subject"] == sub and launch["image"] == IMAGE, "reference launch")
    expected = ["fmriprep", "/data", "/out", "participant", "--participant-label", sub[-2:],
                "--fs-no-resume", "--fs-subjects-dir", "/fs", "--fs-license-file", "/private/license.txt",
                "--skip_bids_validation", "--notrack", "--ignore", "slicetiming", "fieldmaps",
                "--output-spaces", "T1w", "MNI152NLin6Asym:res-2", "--cifti-output", "91k",
                "--nprocs", "6", "--omp-nthreads", "4", "--mem", "24000", "--random-seed", "1234",
                "--skull-strip-fixed-seed", "-w", "/work"]
    require(expected == launch["command"] == ref["command"], "reference protocol")
    require(ref["image"] == IMAGE and ref["node"] == launch["node"] and ref["pid"] == launch["pid"],
            "reference completion record does not match launch")
    require(launch["inputs"] == checked == ref["inputs"], "reference provenance")
    require(candidate["gpu"] == "NVIDIA H200" and 0 < candidate["full_peak"] <= 20_000_000_000,
            "candidate device or memory")
    require(candidate["reconstruction"] == "provided", "anatomical protocol changed")
    require(0 < candidate["volume_seconds"] < candidate["full_seconds"] and
            np.isfinite(ref["elapsed_s"]) and ref["elapsed_s"] > 0, "invalid clocks")
    c_input = candidate["inputs"]
    r_input = ref["inputs"]
    c_t1 = f"{sub}_ses-test_T1w.nii.gz"
    stem = f"{sub}_ses-test_task-fingerfootlips"
    for name, key, folder in [(c_t1, "t1_sha256", "anat"), (stem + "_bold.nii.gz", "bold_sha256", "func"),
                              (stem + "_bold.json", "json_sha256", "func")]:
        require(c_input[name] == r_input[key] == digest(root / "data/standard_v1" / sub / "ses-test" / folder / name), key)
    geometry = r_input["surface_hashes"]
    expected = {"mri/orig.mgz", "mri/orig/001.mgz"}
    expected.update(f"surf/{side}.{item}" for side in ("lh", "rh")
                    for item in ("white", "pial", "graymid", "thickness", "sphere", "sphere.reg", "sulc"))
    require(expected == set(geometry), "missing FS geometry")
    require(candidate["geometry"] == {Path(k).name: v for k, v in geometry.items()}, "FS input changed")
    log = (log_dir / f"{sequence}.log").read_text()
    wall, = re.findall(rf" {sub} exit=0 process_ns=([0-9]+)", log)
    process_s = int(wall) / 1e9
    require(process_s >= candidate["full_seconds"], "invalid candidate wall clock")
    return fnit_path, ref_path, candidate, ref, launch["node"] == candidate["host"], hashes, process_s, acceptance


def pair(root, sub, sequence, tag):
    start = time.perf_counter()
    fnit_path, ref_path, candidate, ref, same_host, hashes, process_s, acceptance = check_pair(root, sub, sequence, tag)
    qc = candidate_qc(fnit_path, candidate)
    stem = f"{sub}_ses-test_task-fingerfootlips"
    func = ref_path / "out" / sub / "ses-test/func"
    mni = one(func, stem + "_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz")
    cifti = one(func, stem + "_*den-91k*bold.dtseries.nii")
    t1 = one(func, stem + "_space-T1w*_desc-preproc_bold.nii.gz")
    masks = list(func.glob(stem + "_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz"))
    require(len(masks) <= 1, "duplicate original masks")
    fixed = root / "runs/expanded_1213/tpl/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz"
    require(digest(fixed) == "e4e2b284170271afdafe26ac0997b2af5a0f5ddac35e28a7e796b52e8bc5adb1", "mask SHA")
    paths = {"reference_mni": mni, "reference_cifti": cifti, "reference_t1w": t1,
             "candidate_receipt": fnit_path / "candidate.json", "reference_receipt": ref_path / "receipt.json",
             "reference_launch": ref_path / "running.json", "reference_inputs": ref_path / "checked.json",
             "template_mask": fixed}
    if masks:
        paths["reference_mask"] = masks[0]
    for key in ("dtseries", "preproc_mni", "preproc_t1w"):
        p = (fnit_path / candidate["paths"][key]).resolve()
        require(p.is_relative_to(fnit_path.resolve()), key)
        paths[key] = p
    before = {k: digest(p) for k, p in paths.items()}
    require(all(before[k] == h for k, h in hashes.items()), "receipt changed")
    require(all(before[key] == candidate["outputs"][key] for key in ("preproc_t1w", "preproc_mni", "dtseries")),
            "candidate output changed")
    vol = volume(paths["preproc_mni"], mni, fixed, masks[0] if masks else None)
    series = ordered_cifti(paths["dtseries"], cifti)
    a, b = image(paths["preproc_t1w"]), image(t1)
    t1_grid = dict(same_grid=bool(grid(a, b)), fnit_shape=list(a.shape), reference_shape=list(b.shape))
    if t1_grid["same_grid"] and np.prod(a.shape[:3]) <= 500000:
        t1_grid["full_grid"] = stats(np.asarray(a.dataobj).reshape(-1, 184).astype(float),
                                     np.asarray(b.dataobj).reshape(-1, 184).astype(float))
    require(before == {k: digest(p) for k, p in paths.items()}, "output changed while scoring")
    require(acceptance == reference_acceptance(root, sub, tag, ref), "reference state changed during scoring")
    return dict(subject=sub, sequence=sequence, reference_tag=tag, candidate_sha=candidate["revision"],
                driver_sha256=candidate["driver_sha256"], source_sha256=candidate["source_sha256"],
                reference_acceptance=acceptance, validator_sha256=digest(Path(__file__).with_name("official_reference.py")),
                device=candidate["gpu"], peak_bytes=candidate["full_peak"], orientation=candidate["orientation"], qc=qc,
                time_scope="one joint reference launch, FNIT volume nested in the continuous API",
                reference_image=IMAGE, same_host=same_host, geometry_checks=16, input_checks=3,
                fnit_joint_process_s=process_s,
                reference_joint_s=ref["elapsed_s"], fnit_joint_api_s=candidate["full_seconds"],
                fnit_volume_api_s=candidate["volume_seconds"], volume_reference_s=None,
                mni=vol, cifti=series, t1w=t1_grid, sha256=before, scorer=digest(Path(__file__)),
                metrics_sha256=digest(Path(__file__).with_name("fmri_metrics.py")),
                scoring_seconds=time.perf_counter() - start, completed_at=datetime.now().astimezone().isoformat())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--subject", required=True)
    cli.add_argument("--reference", required=True)
    cli.add_argument("--sequence", default="sequence2")
    cli.add_argument("--out", required=True, type=Path)
    opts = cli.parse_args()
    summary = pair(opts.root, opts.subject, opts.sequence, opts.reference)
    content = json.dumps(summary, indent=2, allow_nan=False)
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with opts.out.open("x", encoding="utf-8") as f:
        f.write(content)
    print(summary["subject"], summary["mni"]["template_2mm"]["mean_r"], summary["cifti"]["all_91k"]["mean_r"])
