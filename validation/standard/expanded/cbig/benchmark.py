"""CBIG MATLAB and FNIT on the same ten MNI volumes; archived H200 data are scored separately."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import median

import nibabel as nib
import numpy as np
import torch
from fnit import FNIT_convert_space, space_conversion
from scipy.io import loadmat

MAPPING = "h.avgMapping_allSub_RF_ANTs_MNI152_orig_to_fsaverage.mat"
PROJECTION = "CBIG_RF_projectMNI2fsaverage.m"
UPSTREAM_SHA = "d8c1ebf3e636683189d01761eead67ccda08f88a73597db17e9c31ef9c9d7709"
SUBJECTS = [f"sub-{i:02d}" for i in range(1, 11)]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def check(test, reason):
    if not test:
        raise ValueError(reason)


def validate_inputs(args):
    hashes = {
        name: h
        for h, name in (line.split() for line in args.manifest.read_text().splitlines())
    }
    env = read(args.h200 / "environment.json")
    check(env["gpu"] == "NVIDIA H200", "expected an H200 archive")
    maps = [args.assets / "rf_ants" / (h.lower() + MAPPING) for h in "LR"]
    for h, p in zip("LR", maps):
        check(sha(p) == env["geometry"][h][0], "wrong RF-ANTs map")
    records = {}
    for subject in SUBJECTS:
        vbm = read(args.vbm / subject / "candidate.json")
        vol = args.vbm / subject / "T1_GM_to_template_GM.nii.gz"
        t1 = f"{subject}_ses-test_T1w.nii.gz"
        record = read(args.h200 / subject / "record.json")
        check(record["subject"] == vbm["subject"] == subject, "cross-subject mismatch")
        check(vbm["inputs"][t1] == hashes[f"{subject}/ses-test/anat/{t1}"], "wrong T1")
        check(
            sha(vol) == vbm["outputs"][vol.name] == record["source_sha256"], "wrong GM"
        )
        check(0 < record["allocated"] <= 20_000_000_000, "invalid H200 memory record")
        for h in "LR":
            g = args.h200 / subject / "gpu" / f"{h}.fsaverage.164k.func.gii"
            check(sha(g) == record[h]["candidate"], "wrong H200 output")
        records[subject] = record
    check(
        len({r["source_sha256"] for r in records.values()}) == 10, "duplicate volumes"
    )
    return records, maps


def run_matlab(args, maps, sources):
    project = (
        args.cbig
        / "stable_projects/registration/Wu2017_RegistrationFusion/bin"
        / "standalone_scripts_for_MNI_fsaverage_projection"
    )
    projection = project / PROJECTION
    check(sha(projection) == UPSTREAM_SHA, "unexpected upstream CBIG projection source")
    output = args.out / "oracle"
    output.mkdir()
    mriread = args.fs / "matlab/MRIread.m"
    manifest = {
        "threads": 4,
        "cbig_bin": str(project),
        "freesurfer": str(args.fs),
        "projection": str(projection),
        "mriread": str(mriread),
        "left_map": str(maps[0]),
        "right_map": str(maps[1]),
        "sources": [str(p) for p in sources],
        "outputs": [str(output / f"{s}.mat") for s in SUBJECTS],
        "timing": str(output / "clock.json"),
    }
    desc = output / "job.json"
    desc.write_text(json.dumps(manifest))
    env = dict(
        os.environ,
        FREESURFER_HOME=str(args.fs),
        CBIG_CODE_DIR=str(args.cbig),
        FNIT_CB_JOB=str(desc),
        CUDA_VISIBLE_DEVICES="",
    )
    script = str(Path(__file__).with_name("oracle.m").resolve()).replace("'", "''")
    cmd = [
        args.matlab,
        "-nojvm",
        "-nodisplay",
        "-nosplash",
        "-batch",
        f"run('{script}')",
    ]
    start = time.perf_counter()
    with (output / "matlab.log").open("wb") as stream:
        subprocess.run(
            cmd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
            timeout=50,
        )
    clock = read(output / "clock.json")
    check(clock["threads"] == 4 and len(clock["seconds"]) == 10, "bad MATLAB timing")
    return clock, {
        "projection_sha256": sha(projection),
        "mriread_sha256": sha(mriread),
        "freesurfer": (args.fs / "build-stamp.txt").read_text().strip(),
        "matlab": clock["matlab"],
        "matlab_session_seconds": time.perf_counter() - start,
    }


def candidate(source, out, assets, device):
    if device == "cuda:0":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    paths = FNIT_convert_space(
        source=source,
        source_space="MNI152",
        target_space="fsaverage7",
        device=device,
        output_dir=out,
        assets_dir=assets,
    )
    if device == "cuda:0":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if device == "cuda:0":
        check(
            0 < torch.cuda.max_memory_allocated() <= 20_000_000_000, "CUDA peak invalid"
        )
    check(
        [p.name for p in paths] == [f"{h}.fsaverage.164k.func.gii" for h in "LR"],
        "unexpected hemisphere order",
    )
    return seconds


def read_gifti(folder):
    values = []
    for h in "LR":
        image = nib.load(folder / f"{h}.fsaverage.164k.func.gii")
        check(len(image.darrays) == 1, "expected one frame")
        x = image.darrays[0].data
        check(
            x.shape == (163842,) and x.dtype == np.float32 and np.isfinite(x).all(),
            "invalid GIFTI metric",
        )
        values.append(x)
    return np.stack(values)


def metric(out, raw):
    check(
        out.shape == raw.shape == (2, 163842) and np.isfinite(raw).all(),
        "invalid reference",
    )
    errors = np.abs(out - raw)
    rounded = raw.astype(np.float32)
    return {
        "changed_float32": int(np.count_nonzero(out != rounded)),
        "mae_raw": float(errors.mean()),
        "max_abs_raw": float(errors.max()),
        "r": float(np.corrcoef(out.ravel(), raw.ravel())[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vbm", "h200", "assets", "cbig", "fs", "manifest", "out"):
        parser.add_argument(
            "--" + name, type=lambda p: Path(p).resolve(), required=True
        )
    parser.add_argument("--matlab", default="matlab")
    args = parser.parse_args()
    records, maps = validate_inputs(args)
    src = [args.vbm / s / "T1_GM_to_template_GM.nii.gz" for s in SUBJECTS]
    args.out.mkdir(parents=True)
    clock, runtime = run_matlab(args, maps, src)
    torch.set_num_threads(4)
    torch.cuda.synchronize()
    runtime.update(
        {
            "local_gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "nibabel": nib.__version__,
            "numpy": np.__version__,
            "threads": torch.get_num_threads(),
            "fnit_module_sha256": sha(Path(space_conversion.__file__)),
            "map_sha256": [sha(p) for p in maps],
            "h200_archive_sha256": sha(args.h200 / "environment.json"),
        }
    )
    rows = []
    for i, (s, source) in enumerate(zip(SUBJECTS, src)):
        record = records[s]
        folder = args.out / s
        row = {
            "subject": s,
            "gm_sha256": record["source_sha256"],
            "cbig_s": clock["seconds"][i],
            "cbig_with_mat_s": clock["seconds_with_mat"][i],
            "archived_h200_s": record["fnit_s"],
        }
        devices = [("cpu", "cpu"), ("local_gpu", "cuda:0")]
        for name, device in devices if i % 2 == 0 else reversed(devices):
            row[name + "_s"] = candidate(source, folder / name, args.assets, device)
        ref = loadmat(args.out / "oracle" / (s + ".mat"))
        check(
            all(
                ref[k].shape == (1, 163842) and ref[k].dtype == np.float64
                for k in ("left", "right")
            ),
            "unexpected CBIG output type",
        )
        raw = np.vstack([ref["left"], ref["right"]])
        row["reference_array_sha256"] = hashlib.sha256(
            raw.astype("<f8").tobytes()
        ).hexdigest()
        for name, _ in devices + [("archived_h200", None)]:
            files = args.h200 / s / "gpu" if name == "archived_h200" else folder / name
            row[name] = metric(read_gifti(files), raw)
        rows.append(row)
        print(s, row["local_gpu_s"], row["archived_h200"], flush=True)
    summary = {"n": len(rows), "vertices": len(rows) * 2 * 163842}
    for key in ["cbig", "cbig_with_mat", "cpu", "local_gpu", "archived_h200"]:
        summary[key + "_s_median"] = median(r[key + "_s"] for r in rows)
    for key in ("cpu", "local_gpu", "archived_h200"):
        summary[key] = {
            "changed_float32": sum(r[key]["changed_float32"] for r in rows),
            "mae_raw_mean": float(np.mean([r[key]["mae_raw"] for r in rows])),
            "max_abs_raw": max(r[key]["max_abs_raw"] for r in rows),
            "r_min": min(r[key]["r"] for r in rows),
        }
        if key != "archived_h200":
            for cbig in ["cbig", "cbig_with_mat"]:
                summary[key][cbig + "_over_fnit_median"] = median(
                    r[cbig + "_s"] / r[key + "_s"] for r in rows
                )
    data = {"environment": runtime, "summary": summary, "rows": rows}
    text = json.dumps(data, indent=2, allow_nan=False)
    (args.out / "result.json").write_text(text + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
