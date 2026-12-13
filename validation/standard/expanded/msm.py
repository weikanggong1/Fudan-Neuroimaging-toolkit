"""Same prepared sulcal inputs for newMSM CPU and FNIT CUDA, with independent clocks."""

import argparse
import json
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import nibabel as nib
import torch
from validation.standard.anatomy import digest
from validation.standard.prepare_data import SUBJECTS
from validation.standard.run import provenance, write


def prepared(a, s):
    from fnit.msm import prepare_msmsulc_inputs
    from fnit.msm.prepare import _write_gifti

    d = a.root / s
    d.mkdir(parents=True, exist_ok=False)
    subject = a.surfaces / s
    common = dict(
        subject_dir=subject, hcp_assets_dir=a.assets, wb_command=a.wb, parallel=True, cpu_threads=4
    )
    start = time.perf_counter()
    # Standalone sulcal registration needs no white/pial ribbon or mid-surface.
    spheres = []
    mesh = a.assets / "global/templates/standard_mesh_atlases"
    for h, side in (("L", "lh"), ("R", "rh")):
        sphere = d / f"{h}.reg.surf.gii"
        points, faces = nib.freesurfer.io.read_geometry(subject / "surf" / (side + ".sphere.reg"))
        _write_gifti(sphere, points, faces, side)
        atlas = mesh / f"fs_{h}" / f"fsaverage.{h}.sphere.164k_fs_{h}.surf.gii"
        target = (
            mesh
            / f"fs_{h}"
            / f"fs_{h}-to-fs_LR_fsaverage.{h}_LR.spherical_std.164k_fs_{h}.surf.gii"
        )
        dst = d / f"{h}.initial.surf.gii"
        subprocess.run(
            [a.wb, "-surface-sphere-project-unproject", sphere, atlas, target, dst],
            env=dict(os.environ, OMP_NUM_THREADS="4"),
            check=True,
        )
        spheres.append(dst)
    inputs = prepare_msmsulc_inputs(
        initial_spheres=tuple(spheres), output_dir=d / "inputs", **common
    )
    paths = {k: {name: str(v) for name, v in asdict(row).items()} for k, row in inputs.items()}
    record = dict(
        subject=s,
        paths=paths,
        elapsed=time.perf_counter() - start,
        wb=digest(a.wb),
        sha={k: {name: digest(v) for name, v in row.items()} for k, row in paths.items()},
    )
    write(d / "prepared.json", record)
    print(s, record["elapsed"], flush=True)


def load_inputs(d):
    deadline = time.monotonic() + 7200
    while not (d / "prepared.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("No prepared surface for " + d.name)
        time.sleep(10)
    record = json.loads((d / "prepared.json").read_text())
    if record["subject"] != d.name or set(record["paths"]) != {"L", "R"}:
        raise ValueError("Invalid prepared case")
    for hemi, row in record["paths"].items():
        for k, v in row.items():
            if record["sha"][hemi][k] != digest(v):
                raise ValueError("Changed input: " + k)
    return record["paths"]


def registration(a, s):
    d = a.root / s
    entry = load_inputs(d)
    folder = d / a.task
    folder.mkdir()
    rec = dict(
        subject=s,
        host=socket.gethostname(),
        inputs=digest(d / "prepared.json"),
        threads=4,
        script=digest(__file__),
        **provenance(),
    )
    config = a.assets / "MSMConfig/MSMSulcStrainFinalconf"
    if digest(config) != "46b250404cb2570b4f645d8e53c30fabde799663d61761d61cf54ff110318203":
        raise ValueError("Unexpected four-stage MSMSulc configuration")
    if a.task == "native":
        if digest(a.binary) != "af5c04246cfeea19233232168acbc1f31266f28b1a7cb6779b8f1bfa32eb9615":
            raise ValueError("Expected fsl-newmsm 1.0 h442c261_5")
        runconf = folder / "sulc.cnf"
        runconf.write_text(config.read_text().rstrip() + "\n--numthreads=2\n")

        def worker(h):
            x = entry[h]
            command = [
                a.binary,
                "--inmesh=" + x["rotated_sphere"],
                "--refmesh=" + x["reference_sphere"],
                "--indata=" + x["native_sulc"],
                "--refdata=" + x["reference_sulc"],
                "--conf=" + str(runconf),
                "--out=" + str(folder / (h + ".")),
                "--verbose",
            ]
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="2",
                LD_LIBRARY_PATH=a.libraries,
            )
            with (folder / (h + ".log")).open("w") as log:
                subprocess.run(
                    command,
                    env=env,
                    cwd=folder,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=7200,
                    check=True,
                )
            return folder / (h + ".sphere.reg.surf.gii")

        start = time.perf_counter()
        with ThreadPoolExecutor(2) as pool:
            result = dict(zip("LR", pool.map(worker, "LR")))
        rec.update(seconds=time.perf_counter() - start, binary=digest(a.binary))
    else:
        from fnit import FNIT_newmsm
        from fnit.msm import MSMSulcInputs

        device = "cuda:0"
        props = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / props.total_memory), 0)
        inputs = {
            h: MSMSulcInputs(**{k: Path(v) for k, v in row.items()}) for h, row in entry.items()
        }
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = FNIT_newmsm(
            method="msmsulc",
            inputs=inputs,
            output_dir=folder / "spheres",
            config=config,
            execution="optimized",
            parallel=True,
            cpu_threads=4,
            device=device,
            qc_policy="report",
        )
        torch.cuda.synchronize()
        rec.update(
            seconds=time.perf_counter() - start,
            allocated=torch.cuda.max_memory_allocated(),
            device=device,
            gpu=props.name,
        )
        if not 0 < rec["allocated"] <= 20_000_000_000:
            raise ValueError("Invalid peak CUDA allocation")
    rec.update(
        paths={h: str(p) for h, p in result.items()}, sha={h: digest(p) for h, p in result.items()}
    )
    write(folder / "record.json", rec)
    print(s, a.task, rec["seconds"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["prepare", "native", "gpu"])
    for name in ["assets", "surfaces", "root", "wb", "binary"]:
        p.add_argument(
            "--" + name, type=lambda v: Path(v).resolve(), required=name in ("assets", "root")
        )
    p.add_argument("--libraries")
    p.add_argument("--subject", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    a = p.parse_args()
    if len(set(a.subject)) != len(a.subject):
        p.error("Repeated subject")
    for s in a.subject:
        (prepared if a.task == "prepare" else registration)(a, s)


if __name__ == "__main__":
    main()
