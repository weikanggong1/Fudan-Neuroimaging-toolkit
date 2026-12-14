"""Independent, offline reference for ds000114 using a prepared fMRIPrep 25.2.4 filesystem."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import time


IMAGE = "nipreps/fmriprep:25.2.4"
MANIFEST_SHA256 = "37ca2547caba3aa0b7c01434bc7924a7497e097deb9da6de041cd990abc6b475"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    tmp.replace(path)


def source(variable, directory=True):
    value = os.environ.get(variable)
    require(value and ":" not in value and Path(value).is_absolute(), f"expected an absolute path in {variable}")
    target = Path(value)
    require(target.is_dir() if directory else target.is_file(), f"missing {variable}")
    return target


def reference_args(subject):
    return ["fmriprep", "/data", "/out", "participant", "--participant-label", subject[-2:],
            "--fs-no-resume", "--fs-subjects-dir", "/fs", "--fs-license-file", "/private/license.txt",
            "--skip_bids_validation", "--notrack", "--ignore", "slicetiming", "fieldmaps",
            "--output-spaces", "T1w", "MNI152NLin6Asym:res-2", "--cifti-output", "91k",
            "--nprocs", "6", "--omp-nthreads", "4", "--mem", "24000", "--random-seed", "1234",
            "--skull-strip-fixed-seed", "-w", "/work"]


def valid_header(image, kind):
    """Inspect only headers here. The scorer checks physical grids, coordinates and signals."""
    opener = gzip.open if image.name.endswith(".gz") else open
    with opener(image, "rb") as stream:
        header = stream.read(544)
    if len(header) < 348:
        return False
    endian = "<" if struct.unpack_from("<i", header)[0] in (348, 540) else ">"
    size = struct.unpack_from(endian + "i", header)[0]
    if size == 348 and header[344:347] == b"n+1":
        dims = struct.unpack_from(endian + "8h", header, 40)
        tr = struct.unpack_from(endian + "f", header, 92)[0]
    elif size == 540 and len(header) >= 540 and header[4:7] == b"n+2":
        dims = struct.unpack_from(endian + "8q", header, 16)
        if kind == "cifti":
            bits = struct.unpack_from(endian + "h", header, 14)[0]
            offset = struct.unpack_from(endian + "q", header, 168)[0]
            return (dims[:7] == (6, 1, 1, 1, 1, 184, 91282) and bits in (32, 64) and offset >= 544
                    and image.stat().st_size >= offset + 184 * 91282 * (bits // 8))
        tr = struct.unpack_from(endian + "d", header, 136)[0]
    else:
        return False
    return (kind in ("mni", "t1w") and dims[0] == 4 and min(dims[1:4]) > 0 and dims[4] == 184
            and abs(tr - 2.5) < 1e-5 and (kind != "mni" or dims[1:4] == (91, 109, 91)))


def reference_acceptance(root, subject, tag, receipt):
    """Validate the selected official run independently of its wrapper exit status."""
    require(re.fullmatch(r"sub-(?:0[1-9]|10)", subject) and
            re.fullmatch("ref" + subject[-2:] + r"[a-z]?", tag), "reference identity")
    folder = root / "runs/finish2226/fprep" / tag
    log = root / "logs/finish2226/fprep" / (tag + ".log")
    reason = []
    rc = receipt.get("returncode")
    if type(rc) is not int or rc != 0:
        reason.append("nonzero_exit")
    if (receipt.get("subject") != subject or receipt.get("image") != IMAGE
            or receipt.get("command") != reference_args(subject)):
        reason.append("protocol")
    log_data = log.read_bytes() if log.is_file() else b""
    # fMRIPrep 25.2.4 cli/run.py only emits this in the workflow's successful else branch.
    if b"fMRIPrep finished successfully!" not in log_data:
        reason.append("no_success_marker")
    if re.search(rb"Saving crash info|\bERROR\b|\[Node\] Error on|fMRIPrep failed:", log_data):
        reason.append("logged_failure")
    crashes = sum(1 for _, _, files in os.walk(folder) for name in files
                  if re.match(r"^crash(?:[._-]|$)", name, re.IGNORECASE))
    if crashes:
        reason.append("crash_files")
    out = folder / "out"
    func = out / subject / "ses-test/func"
    stem = f"{subject}_ses-test_task-fingerfootlips_"
    sizes = {}
    for key, pattern in [("mni", "space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"),
                         ("t1w", "space-T1w*_desc-preproc_bold.nii.gz"),
                         ("cifti", "space-fsLR_den-91k*bold.dtseries.nii")]:
        matches = list(func.glob(stem + pattern))
        if len(matches) != 1:
            reason.append(key + "_missing_or_duplicate")
            continue
        image = matches[0]
        if not image.is_file() or not image.resolve().is_relative_to(out.resolve()):
            reason.append(key + "_path")
            continue
        size = image.stat().st_size
        sizes[key] = size
        if size <= 100_000 or receipt.get("products", {}).get(str(image.relative_to(out))) != size:
            reason.append(key + "_size")
            continue
        try:
            if not valid_header(image, key):
                reason.append(key + "_header")
        except (OSError, EOFError, struct.error):
            reason.append(key + "_unreadable")
    if "acceptance" in receipt and receipt["acceptance"].get("accepted") is not True:
        reason.append("launcher_rejected")
    return dict(accepted=not reason, returncode=rc, reasons=reason, crash_files=crashes, product_bytes=sizes,
                log_sha256=hashlib.sha256(log_data).hexdigest())


def image_config():
    rootfs = source("FMRIPREP_ROOTFS")
    oci = source("FMRIPREP_OCI")
    manifest = oci / "manifest.json"
    config = oci / "config.json"
    require(digest(manifest) == MANIFEST_SHA256, "wrong fMRIPrep manifest")
    metadata = json.loads(manifest.read_bytes())["config"]
    require(metadata["digest"] == "sha256:" + digest(config) and metadata["size"] == config.stat().st_size,
            "fMRIPrep image configuration mismatch")
    require((rootfs / "app/.pixi/envs/fmriprep/bin/fmriprep").exists(), "fMRIPrep entry point is missing")
    disabled = rootfs / "opt/freesurfer/bin/recon-all"
    require(disabled.is_file() and not (disabled.stat().st_mode & 0o111), "reconstruction must be disabled")
    cfg = json.loads(config.read_bytes())["config"]
    env = dict(v.split("=", 1) for v in cfg["Env"])
    for entry in env["PATH"].split(":"):
        if entry.startswith("/"):
            binary = rootfs / entry.lstrip("/") / "recon-all"
            require(not binary.is_file() or not (binary.stat().st_mode & 0o111), "executable reconstruction on PATH")
    return rootfs, env


def prepare(root, directory, subject):
    data = root / "data/standard_v1"
    manifest = {line.split()[1].lstrip("*"): line.split()[0]
                for line in (data / "SHA256SUMS").read_text().splitlines() if line.strip()}
    stem = subject + "_ses-test"
    relative = Path(subject) / "ses-test"
    task = stem + "_task-fingerfootlips"
    files = {"t1_sha256": relative / "anat" / (stem + "_T1w.nii.gz"),
             "bold_sha256": relative / "func" / (task + "_bold.nii.gz"),
             "json_sha256": relative / "func" / (task + "_bold.json")}
    events = relative / "func" / (task + "_events.tsv")
    for file in [*files.values(), Path("dataset_description.json")] + ([events] if (data / events).is_file() else []):
        output = directory / "bids" / file
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(data / file, output)
        require(digest(output) == manifest[str(file)], "standard BIDS checksums do not match")
    checked = {k: manifest[str(file)] for k, file in files.items()}

    previous = source("FMRIPREP_SUBJECTS_DIR") / subject
    binding = json.loads((previous / "verified.json").read_bytes())
    require(binding["input_sha256"] == checked["t1_sha256"], "previous reconstruction has another T1")
    matching = root / "runs/expanded_1213/surfaces" / subject
    fs = directory / "fs" / subject
    for name in ("mri", "surf", "label", "stats"):
        shutil.copytree(previous / name, fs / name)
    (fs / "scripts").mkdir()
    surfaces = ["mri/orig.mgz", "mri/orig/001.mgz"]
    for side in ("lh", "rh"):
        surfaces += [f"surf/{side}.{part}" for part in
                     ("sphere", "sphere.reg", "sulc", "white", "pial", "thickness")]
    for side in ("lh", "rh"):
        graymid = f"surf/{side}.graymid"
        shutil.copyfile(matching / graymid, fs / graymid)
        surfaces.append(graymid)
    checked["surface_hashes"] = {name: digest(matching / name) for name in surfaces}
    verify_geometry(checked, fs)
    fs.with_name(stem).symlink_to(subject, target_is_directory=True)
    write_json(directory / "checked.json", checked)
    return checked


def verify_geometry(checked, fs):
    require(len(checked["surface_hashes"]) == 16 and
            all(digest(fs / name) == h for name, h in checked["surface_hashes"].items()), "anatomical mismatch")


def command(directory, subject, cores):
    rootfs, env = image_config()
    proot = source("FMRIPREP_PROOT", directory=False)
    templateflow = source("TEMPLATEFLOW_HOME")
    license_path = source("FS_LICENSE", directory=False)
    env.update(FS_LICENSE="/private/license.txt", TEMPLATEFLOW_HOME="/tf", TEMPLATEFLOW_AUTOUPDATE="false",
               TEMPLATEFLOW_USE_DATALAD="false", PYTHONDONTWRITEBYTECODE="1", NO_ET="1", NIPYPE_NO_ET="1",
               CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg", HOME="/home/runner", USER="runner", TMPDIR="/tmp",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="4", FMRIPREP_NO_ET="1")
    cmd = ["nice", "-n", "12", "taskset", "-c", cores, str(proot), "-r", str(rootfs), "-w", "/work"]
    for name in ("work", "out", "home", "tmp"):
        (directory / name).mkdir()
    for src, dest in [("/dev", "/dev"), ("/proc", "/proc"), ("/sys", "/sys"),
                      (directory / "work", "/work"), (directory / "out", "/out"), (directory / "home", "/home/runner"),
                      (directory / "tmp", "/tmp"), (directory / "fs", "/fs"), (directory / "bids", "/data"),
                      (templateflow, "/tf"), (license_path, "/private/license.txt")]:
        cmd.extend(["-b", f"{src}:{dest}"])
    cmd.extend(["/usr/bin/env", "-i", *(f"{k}={v}" for k, v in env.items()), *reference_args(subject)])
    outside = {"PATH": "/usr/bin:/bin", "TMPDIR": str(directory / "tmp")}
    if os.environ.get("FMRIPREP_PROOT_LIB"):
        outside["LD_LIBRARY_PATH"] = str(source("FMRIPREP_PROOT_LIB"))
    return cmd, outside


def run(root, subject, tag, cores):
    require(re.fullmatch(r"sub-(?:0[1-9]|10)", subject), "subject")
    require(re.fullmatch("ref" + subject[-2:] + "[a-z]?", tag), "reference tag for this subject")
    require(re.fullmatch(r"[0-9]+(?:[-,][0-9]+)*", cores), "CPU list")
    logs = root / "logs/finish2226/fprep"
    q = root / "runs/finish2226/fprep" / tag
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"{subject[-2:]}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (logs / f"{tag}.log").exists() and not q.exists(), "use a new approved tag")
        q.mkdir(parents=True)
        cmd, outside = command(q, subject, cores)
        inputs = prepare(root, q, subject)
        run = dict(subject=subject, inputs=inputs, command=reference_args(subject), image=IMAGE,
                   image_manifest_sha256=MANIFEST_SHA256, node=socket.gethostname(), cpu_affinity=cores)
        with (logs / f"{tag}.log").open("x") as stream:
            run["start"] = time.time()
            t = time.monotonic()
            job = subprocess.Popen(cmd, env=outside, stdout=stream, stderr=subprocess.STDOUT)
            run["pid"] = job.pid
            write_json(q / "running.json", run)
            run["returncode"] = job.wait()
            run["elapsed_s"] = time.monotonic() - t
        run["end"] = time.time()
        run["products"] = {str(f.relative_to(q / "out")): f.stat().st_size for f in (q / "out").rglob("*bold*")
                           if f.name.endswith((".dtseries.nii", ".nii.gz"))}
        run["acceptance"] = reference_acceptance(root, subject, tag, run)
        try:
            verify_geometry(inputs, q / "fs" / subject)
        except (OSError, ValueError):
            run["acceptance"]["accepted"] = False
            run["acceptance"]["reasons"].append("geometry_changed")
        write_json(q / "receipt.json", run)
        (logs / f"{tag}.exit").write_text(f"{run['returncode']}\n")
        accepted = run["acceptance"]["accepted"]
        (logs / f"{tag}.accepted").write_text(f"{int(accepted)}\n")
        print(subject, tag, "raw_exit", run["returncode"], "accepted", accepted, run["elapsed_s"])
        return run["returncode"] or (0 if accepted else 12)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--subject", required=True)
    cli.add_argument("--reference", required=True)
    cli.add_argument("--cores", required=True)
    args = cli.parse_args()
    sys.exit(run(args.root.resolve(), args.subject, args.reference, args.cores))
