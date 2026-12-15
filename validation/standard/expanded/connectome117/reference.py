"""Independent CPU reference, separate from FNIT runtime. No reconstruction."""

import os
import socket
import subprocess
import time

import nibabel as nib
import numpy as np
from inputs import case, load, parse, save, sha

threads = 2
seed_budget = 10000


def track_and_connect(cmd, atlas):
    """Run the independent iFOD2 and four downstream matrix commands."""
    cmd(
        "track",
        "tckgen",
        "wm_norm.nii",
        "tracks.tck",
        "-algorithm",
        "iFOD2",
        "-seed_gmwmi",
        "gmwmi_dwi.nii",
        "-act",
        "five_dwi.nii",
        "-seeds",
        seed_budget,
        "-select",
        0,
        "-maxlength",
        250,
        "-angle",
        45,
        "-cutoff",
        0.1,
        "-samples",
        3,
        "-power",
        0.5,
        "-config",
        "TckgenEarlyExit",
        "false",
        n=1,
    )
    cmd(
        "sift2",
        "tcksift2",
        "tracks.tck",
        "wm_norm.nii",
        "weights.txt",
        "-act",
        "five_dwi.nii",
    )
    cmd(
        "sample",
        "tcksample",
        "tracks.tck",
        "fa.nii",
        "sample.txt",
        "-precise",
        "-stat_tck",
        "mean",
    )
    metrics = {
        "count": [],
        "sift2_fbc": ["-tck_weights_in", "weights.txt"],
        "mean_length": [
            "-tck_weights_in",
            "weights.txt",
            "-scale_length",
            "-stat_edge",
            "mean",
        ],
        "mean_fa": [
            "-tck_weights_in",
            "weights.txt",
            "-scale_file",
            "sample.txt",
            "-stat_edge",
            "mean",
        ],
    }
    for k, extra in metrics.items():
        cmd(
            k,
            "tck2connectome",
            "tracks.tck",
            atlas,
            k + ".csv",
            "-symmetric",
            "-assignment_radial_search",
            4,
            *extra,
        )
    return metrics


def original(args, i):
    B = args.reference_bin.resolve(strict=True)
    py = args.reference_python.resolve(strict=True)
    lut = args.lut.resolve(strict=True)
    R = args.output
    s = case(i)
    opts, binding = load(args, i)
    out = R / "reference" / s
    out.mkdir(parents=True, exist_ok=False)
    times = {}
    conf = out / "mrtrix.conf"
    conf.write_text(
        "RealignTransform: false\nNIfTIUseSform: true\nNIfTIAutoLoadJSON: false\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ["PYTHONPATH", "PYTHONHOME", "FREESURFER_HOME", "FS_LICENSE"]
    }
    env.update(
        PATH=f"{B}:" + env["PATH"],
        CUDA_VISIBLE_DEVICES="",
        MRTRIX_CONFIGFILE=str(conf),
        MRTRIX_RNG_SEED="0",
        MRTRIX_NTHREADS="2",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        TMPDIR=str(out),
    )

    def cmd(name, tool, *args, n=threads):
        c = ([py] if tool in ("5ttgen", "dwi2response") else []) + [
            B / tool,
            *args,
            "-nthreads",
            n,
        ]
        c = list(map(str, c))
        print(time.strftime("%T"), s, name, flush=True)
        with (out / f"{name}.log").open("w") as log:
            t = time.perf_counter()
            p = subprocess.run(
                c, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            elapsed = time.perf_counter() - t
        times[name] = dict(argv=c, seconds=elapsed, returncode=p.returncode, tool=tool)
        save(out / "commands.json", times)
        if p.returncode:
            print((out / f"{name}.log").read_text()[-1600:], flush=True)
        p.check_returncode()

    d = opts["dwi"]
    seg = opts["t1_segmentation"]
    mask = opts["brain_mask"]
    atlas = opts["atlas_dwi"]
    start = time.perf_counter()
    cmd(
        "gradients",
        "mrinfo",
        d,
        "-fslgrad",
        opts["bvecs"],
        opts["bvals"],
        "-config",
        "RealignTransform",
        "true",
        "-dwgrad",
    )
    scheme = np.loadtxt(out / "gradients.log")
    assert scheme.shape == (117, 4) and np.isfinite(scheme).all()
    grad = ["-grad", "gradients.log"]
    cmd("tensor", "dwi2tensor", d, "tensor.mif", *grad, "-mask", mask)
    cmd("fa", "tensor2metric", "tensor.mif", "-fa", "fa.nii", "-mask", mask)
    cmd("dilate", "maskfilter", mask, "dilate", "dilate.mif", "-npass", 2)
    cmd("erode", "maskfilter", mask, "erode", "erode.mif", "-npass", 2)
    cmd(
        "five",
        "5ttgen",
        "freesurfer",
        seg,
        "five.nii",
        "-lut",
        lut,
        "-nocrop",
        "-sgm_amyg_hipp",
    )
    cmd("gmwmi", "5tt2gmwmi", "five.nii", "gmwmi.nii")
    t = time.perf_counter()
    for old, new in [("five", "five_dwi"), ("gmwmi", "gmwmi_dwi")]:
        vol = nib.load(out / (old + ".nii"))
        assert np.allclose(vol.affine, nib.load(seg).affine, atol=0.001)
        affine = np.linalg.inv(np.asarray(binding["DWI_to_T1"])) @ nib.load(seg).affine
        nifti = nib.Nifti2Image(vol.get_fdata(dtype=np.float32), affine)
        nifti.set_sform(affine, code=1)
        nifti.header.set_zooms(tuple(vol.header.get_zooms()))
        nib.save(nifti, out / (new + ".nii"))
    mapped = time.perf_counter() - t
    cmd(
        "response",
        "dwi2response",
        "dhollander",
        d,
        "wm.txt",
        "gm.txt",
        "csf.txt",
        *grad,
        "-mask",
        mask,
    )
    cmd(
        "fod",
        "dwi2fod",
        "msmt_csd",
        d,
        "wm.txt",
        "wm.mif",
        "gm.txt",
        "gm.mif",
        "csf.txt",
        "csf.mif",
        *grad,
        "-mask",
        "dilate.mif",
        "-lmax",
        "8,0,0",
    )
    cmd(
        "normalise",
        "mtnormalise",
        "wm.mif",
        "wm_norm.nii",
        "gm.mif",
        "gm_norm.mif",
        "csf.mif",
        "csf_norm.mif",
        "-mask",
        "erode.mif",
    )
    metrics = track_and_connect(cmd, atlas)
    elapsed = time.perf_counter() - start
    assert "10000 seeds" in (out / "track.log").read_text()
    with (out / "wm.mif").open("rb") as f:
        header = f.read(32768).split(b"\nEND\n", 1)[0].decode().splitlines()
    applied = np.array(
        [
            np.fromstring(line.split(":")[1], sep=",")
            for line in header
            if line.startswith("prior_dw_scheme:")
        ]
    )
    assert np.allclose(scheme, applied, atol=1e-8, rtol=1e-8)
    tracks = nib.streamlines.load(out / "tracks.tck")
    count = len(tracks.tractogram.streamlines)
    assert (
        count > 0
        and np.loadtxt(out / "weights.txt").shape == (count,)
        and np.loadtxt(out / "sample.txt").shape == (count,)
    )
    for name in metrics:
        m = np.loadtxt(out / (name + ".csv"), delimiter=",")
        assert m.shape == (84, 84) and np.all(np.isfinite(m)) and np.array_equal(m, m.T)
    info = dict(
        gradient_delta=float(np.max(np.abs(scheme - applied))),
        scheme=sha(out / "gradients.log"),
        raw_fod=sha(out / "wm.mif"),
        case=i,
        host=socket.gethostname(),
        binding=sha(R / "bindings" / s / "binding.json"),
        input_files=binding["files"],
        seeds=seed_budget,
        seed=0,
        threads=threads,
        tracking_threads=1,
        track_count=count,
        seconds=elapsed,
        transform_header_seconds=mapped,
        steps={k: c["seconds"] for k, c in times.items()},
        binaries={c["tool"]: sha(B / c["tool"]) for c in times.values()},
        version=subprocess.check_output(
            [B / "tckgen", "-version"], env=env, stderr=subprocess.STDOUT, text=True
        ).splitlines()[0],
        artifacts={
            p.name: sha(p)
            for p in out.iterdir()
            if p.suffix in [".csv", ".txt", ".nii", ".tck", ".json"]
        },
    )
    save(out / "final.json", info)
    print("COMPLETED", s, count, elapsed, flush=True)


if __name__ == "__main__":
    args = parse(reference=True)
    for i in args.cases:
        original(args, i)
