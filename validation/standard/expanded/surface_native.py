"""Independent FreeSurfer, FSL newMSM and Workbench surface-only reference."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

import nibabel as nib
import numpy as np


TOOLS = {
    "wb": "f32dd301318a9ae54fb7fdb2d9503250669f5ed26e53b34872bb32a8b8a02328",
    "msm": "af5c04246cfeea19233232168acbc1f31266f28b1a7cb6779b8f1bfa32eb9615",
    "convert": "2d75fe9e2bf10834388df9f65dbd500497a2667b9cc108ff6dfff93a10c2e0e1",
}
MSM_LIBRARIES = {
    "libfsl-newmeshreg.so": "a71f98e4349836194414d0bf0350ea2e0a2d1e109de6ca5b3847e8265fd30fac",
    "libfsl-newresampler.so": "b3445ab3cdeaa84d7f3b7f56e8ea5a641c8f3aec778985abbefef97f8d0b1550",
}
# The release HCP configuration has no thread directive. Hash the effective copy as well.
SINGLE_THREAD_CONFIG = "2161d00a4253e9533c28f76c52e71044609b3372edbe27ed5e512b22b2615147"
CONFIG = "46b250404cb2570b4f645d8e53c30fabde799663d61761d61cf54ff110318203"
DSEG = "9c25e63edec37b3876756b749a3f0127511c6b63bf2855060a44007bb479b987"
LABELS = {
    26: "ACCUMBENS_LEFT", 58: "ACCUMBENS_RIGHT", 18: "AMYGDALA_LEFT",
    54: "AMYGDALA_RIGHT", 16: "BRAIN_STEM", 11: "CAUDATE_LEFT",
    50: "CAUDATE_RIGHT", 8: "CEREBELLUM_LEFT", 47: "CEREBELLUM_RIGHT",
    28: "DIENCEPHALON_VENTRAL_LEFT", 60: "DIENCEPHALON_VENTRAL_RIGHT",
    17: "HIPPOCAMPUS_LEFT", 53: "HIPPOCAMPUS_RIGHT", 13: "PALLIDUM_LEFT",
    52: "PALLIDUM_RIGHT", 12: "PUTAMEN_LEFT", 51: "PUTAMEN_RIGHT",
    10: "THALAMUS_LEFT", 49: "THALAMUS_RIGHT",
}
HEMIS = (("L", "lh"), ("R", "rh"))
SURFACES = ("white", "pial", "graymid", "sphere", "sphere.reg", "thickness", "sulc")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
    tmp.replace(path)


def msm_environment(libraries):
    return dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1", OMP_DYNAMIC="FALSE",
                MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
                LC_ALL="C.UTF-8", LD_LIBRARY_PATH=libraries)


def verify_msm_build(binary, environment):
    require(digest(binary) == TOOLS["msm"], "Unexpected newMSM executable")
    # The registration implementation is in shared libraries, not the small launcher.
    result = subprocess.run(["ldd", str(binary)], env=environment, stdout=subprocess.PIPE,
                            text=True, timeout=30, check=True)
    linked = {}
    for line in result.stdout.splitlines():
        name, arrow, value = line.strip().partition(" => ")
        if arrow and name in MSM_LIBRARIES:
            linked[name] = digest(value.rsplit(" (", 1)[0])
    require(linked == MSM_LIBRARIES, "Unexpected newMSM registration libraries")
    return linked


def write_msm_config(source, target):
    require(digest(source) == CONFIG, "Wrong four-stage MSMSulc configuration")
    with target.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(source.read_text().rstrip() + "\n--numthreads=1\n")
    require(digest(target) == SINGLE_THREAD_CONFIG, "Wrong newMSM thread setting")


def verify_msm_log(path):
    lines = [" ".join(line.split()) for line in path.read_text().splitlines()]
    expected = {
        "Number of execution threads:": "1",
        "Optimiser per level:": "AFFINE DISCRETE DISCRETE DISCRETE",
        "Similarity measure per level:": "2 2 2 2",
        "Max iterations per level:": "50 10 15 15",
        "Discrete implementation:": "HOCR",
    }
    for key, value in expected.items():
        require([line for line in lines if line.startswith(key)] == [key + " " + value],
                f"Unexpected newMSM setting in {path.name}: {key}")


def msm_files(case, mesh, side):
    return {
        "rotated_sphere": case / side / "rotated.surf.gii",
        "reference_sphere": mesh / f"fsaverage.{side}_LR.spherical_std.164k_fs_LR.surf.gii",
        "native_sulc": case / side / "inverted.shape.gii",
        "reference_sulc": mesh / f"{side}.refsulc.164k_fs_LR.shape.gii",
    }


def array_hashes(paths):
    # Different GIFTI provenance strings are expected. Include the triangle arrays.
    return {name: [hashlib.sha256(np.ascontiguousarray(a.data).tobytes()).hexdigest()
                   for a in nib.load(path).darrays] for name, path in paths.items()}


def msm_args(paths, config, prefix):
    return ["--inmesh=" + str(paths["rotated_sphere"]),
            "--refmesh=" + str(paths["reference_sphere"]),
            "--indata=" + str(paths["native_sulc"]),
            "--refdata=" + str(paths["reference_sulc"]),
            "--conf=" + str(config), "--out=" + str(prefix), "--verbose"]


def volume_inputs(volume, subject):
    prior = volume / subject
    manifest = read(prior / "candidate.json")
    require(manifest["subject"] == subject and manifest["frames"] == 184, "Wrong volume")
    bold = {}
    for key, space in (("preproc_t1w", "T1w"), ("preproc_mni", "MNI152NLin6Asym")):
        path, = (prior / "derivatives").rglob(f"*space-{space}*desc-preproc_bold.nii.gz")
        require(digest(path) == manifest["outputs"][key], "Changed volume " + key)
        img = nib.load(path)
        require(img.ndim == 4 and img.shape[3] == 184
                and np.isclose(img.header.get_zooms()[3], 2.5), "Unexpected fMRI protocol")
        bold[key] = path
    return bold


def run(a):
    sub = a.subject
    dest = a.out / sub
    dest.mkdir(exist_ok=False, parents=True)
    mesh = a.assets / "global/templates/standard_mesh_atlases"
    config = a.assets / "MSMConfig/MSMSulcStrainFinalconf"
    dseg = a.assets / "fmriprep/tpl-MNI152NLin6Asym_res-02_atlas-HCP_dseg.nii.gz"
    surf = a.surfaces / sub / "surf"
    tools = dict(wb=a.wb, msm=a.msm, convert=a.fs_home / "bin/mris_convert")
    require({k: digest(p) for k, p in tools.items()} == TOOLS, "Unexpected software build")
    require(digest(config) == CONFIG and digest(dseg) == DSEG, "Wrong atlas or MSM configuration")
    bold = volume_inputs(a.volume, sub)
    inputs = {name: digest(path) for name, path in bold.items()}
    inputs["orig.mgz"] = digest(surf.parent / "mri/orig.mgz")
    for _, hemi in HEMIS:
        for k in SURFACES:
            name = hemi + "." + k
            inputs[name] = digest(surf / name)
    atlas = {str(p.relative_to(mesh)): digest(p) for p in sorted(mesh.rglob("*.gii"))}
    stages = {}
    commands = []
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1", OMP_DYNAMIC="FALSE",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1", CUDA_VISIBLE_DEVICES="", LC_ALL="C.UTF-8")
    fs = dict(env, FREESURFER_HOME=str(a.fs_home), LD_LIBRARY_PATH=a.fs_libs)
    msm = msm_environment(a.msm_libs)
    linked = verify_msm_build(a.msm, msm)
    conf = dest / "sulc.cnf"
    write_msm_config(config, conf)
    start = time.perf_counter()

    def command(label, binary, *args, environment=env):
        argv = list(map(str, (binary, *args)))
        commands.append(dict(step=label, args=argv))
        print(sub, label, flush=True)
        with (dest / (label + ".log")).open("x") as log:
            before = time.perf_counter()
            subprocess.run(argv, cwd=dest, env=environment, check=True, stdout=log,
                           stderr=subprocess.STDOUT, timeout=3600)
            stages[label] = time.perf_counter() - before

    def wb(label, *args):
        command(label, a.wb, *args)

    def prepare(h, hemi):
        d = dest / h
        d.mkdir()
        for name in ("white", "pial", "graymid", "sphere", "sphere.reg"):
            flags = ("--to-scanner",) if name in ("white", "pial", "graymid") else ()
            command(h + "_fs_" + name, tools["convert"], *flags, surf / f"{hemi}.{name}",
                    d / f"{name}.surf.gii", environment=fs)
        for name in ("thickness", "sulc"):
            command(h + "_fs_" + name, tools["convert"], "-c", surf / f"{hemi}.{name}",
                    surf / f"{hemi}.white", d / f"{hemi}.{name}.shape.gii", environment=fs)
        wb(h + "_initial", "-surface-sphere-project-unproject", d / "sphere.reg.surf.gii",
           mesh / f"fs_{h}/fsaverage.{h}.sphere.164k_fs_{h}.surf.gii",
           mesh / f"fs_{h}/fs_{h}-to-fs_LR_fsaverage.{h}_LR.spherical_std.164k_fs_{h}.surf.gii",
           d / "initial.surf.gii")
        wb(h + "_roi", "-metric-math", "abs(x) > 0", d / "raw.shape.gii",
           "-var", "x", d / f"{hemi}.thickness.shape.gii")
        wb(h + "_fill", "-metric-fill-holes", d / "graymid.surf.gii",
           d / "raw.shape.gii", d / "filled.shape.gii")
        wb(h + "_islands", "-metric-remove-islands", d / "graymid.surf.gii",
           d / "filled.shape.gii", d / "roi.shape.gii")
        wb(h + "_affine", "-surface-affine-regression", d / "sphere.surf.gii",
           d / "initial.surf.gii", d / "affine.mat")
        wb(h + "_rotate", "-surface-apply-affine", d / "sphere.surf.gii",
           d / "affine.mat", d / "unscaled.surf.gii")
        wb(h + "_radius", "-surface-modify-sphere", d / "unscaled.surf.gii",
           "100", d / "rotated.surf.gii")
        wb(h + "_sulc", "-metric-math", "-x", d / "inverted.shape.gii",
           "-var", "x", d / f"{hemi}.sulc.shape.gii")

    def register(h, hemi):
        args = msm_args(msm_files(dest, mesh, h), conf, dest / h / "msm.")
        command(h + "_newmsm", a.msm, *args, environment=msm)

    def project(h, hemi):
        d = dest / h
        sphere = d / "msm.sphere.reg.surf.gii"
        atlas_sphere = mesh / f"{h}.sphere.32k_fs_LR.surf.gii"
        wb(h + "_area", "-surface-resample", d / "graymid.surf.gii", sphere,
           atlas_sphere, "BARYCENTRIC", d / "area.surf.gii")
        wb(h + "_ribbon", "-volume-to-surface-mapping", bold["preproc_t1w"],
           d / "graymid.surf.gii", d / "native.func.gii", "-ribbon-constrained",
           d / "white.surf.gii", d / "pial.surf.gii")
        wb(h + "_dilate", "-metric-dilate", d / "native.func.gii", d / "graymid.surf.gii",
           10, d / "dilated.func.gii", "-nearest")
        wb(h + "_native_mask", "-metric-mask", d / "dilated.func.gii",
           d / "roi.shape.gii", d / "masked.func.gii")
        wb(h + "_resample", "-metric-resample", d / "masked.func.gii", sphere,
           atlas_sphere, "ADAP_BARY_AREA", d / "atlas.func.gii",
           "-area-surfs", d / "graymid.surf.gii", d / "area.surf.gii",
           "-current-roi", d / "roi.shape.gii")
        wb(h + "_atlas_mask", "-metric-mask", d / "atlas.func.gii",
           mesh / f"{h}.atlasroi.32k_fs_LR.shape.gii", dest / f"{h}.func.gii")

    with ThreadPoolExecutor(max_workers=2) as pool:
        for stage in (prepare, register, project):
            before = time.perf_counter()
            futures = [pool.submit(stage, h, hemi) for h, hemi in HEMIS]
            for future in futures:
                future.result()
            stages[stage.__name__ + "_wall"] = time.perf_counter() - before

    before = time.perf_counter()
    labels = dest / "labels.txt"
    labels.write_text("".join(f"{name}\n{k} 10 80 140 255\n" for k, name in LABELS.items()))
    # Workbench names the starting side of each axis. RPI produces LAS in nibabel.
    wb("reorient_seg", "-volume-reorient", dseg, "RPI", dest / "labels.nii")
    wb("reorient_bold", "-volume-reorient", bold["preproc_mni"], "RPI", dest / "mni.nii")
    wb("structures", "-volume-label-import", dest / "labels.nii", labels, dest / "dseg.nii")
    wb("assembly", "-cifti-create-dense-timeseries", dest / "reference.dtseries.nii",
       "-volume", dest / "mni.nii", dest / "dseg.nii",
       "-left-metric", dest / "L.func.gii", "-roi-left", mesh / "L.atlasroi.32k_fs_LR.shape.gii",
       "-right-metric", dest / "R.func.gii", "-roi-right", mesh / "R.atlasroi.32k_fs_LR.shape.gii",
       "-timestep", "2.5")
    stages["cifti_wall"] = time.perf_counter() - before
    elapsed = time.perf_counter() - start
    for h, _ in HEMIS:
        verify_msm_log(dest / f"{h}_newmsm.log")
    msm_record = dict(
        config=digest(conf), libraries=linked,
        logs={h: digest(dest / f"{h}_newmsm.log") for h, _ in HEMIS},
        arrays={h: array_hashes(msm_files(dest, mesh, h)) for h, _ in HEMIS},
    )
    write(dest / "commands.json", commands)
    names = ["L.func.gii", "R.func.gii", "reference.dtseries.nii",
             "L/msm.sphere.reg.surf.gii", "R/msm.sphere.reg.surf.gii"]
    result = nib.load(dest / "reference.dtseries.nii")
    require(result.shape == (184, 91282) and np.isfinite(np.asarray(result.dataobj)).all(),
            "Invalid reference CIFTI")
    write(dest / "reference.json", dict(subject=sub, seconds=elapsed, stages=stages,
          script=digest(__file__), host=socket.gethostname(), inputs=inputs, atlas=atlas,
          volume=digest(a.volume / sub / "candidate.json"), config=CONFIG, dseg=DSEG,
          commands=digest(dest / "commands.json"), tools=TOOLS, msm=msm_record,
          outputs={name: digest(dest / name) for name in names}))
    print("complete", sub, elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("surfaces", "volume", "assets", "fs-home", "wb", "msm", "out"):
        parser.add_argument("--" + key, type=lambda p: Path(p).resolve(), required=True)
    for key in ("fs-libs", "msm-libs"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--subject", required=True, choices=[f"sub-{i:02}" for i in range(1, 11)])
    run(parser.parse_args())

