"""Repeat only the independent CPU reference, starting from its own volumes."""

import os
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inputs import case, load, parse, read, save, sha
from reference import track_and_connect, threads


def repeat(args, i):
    name = case(i)
    inp, binding = load(args, i)
    reference = args.output / "reference" / name
    proof = read(reference / "final.json")
    assert proof["seed"] == 0 and proof["seeds"] == 10000
    assert proof["binding"] == sha(args.output / "bindings" / name / "binding.json")
    out = args.output / "repeat" / name
    out.mkdir(parents=True, exist_ok=False)
    for filename in ("wm_norm.nii", "gmwmi_dwi.nii", "five_dwi.nii", "fa.nii"):
        assert sha(reference / filename) == proof["artifacts"][filename]
        (out / filename).symlink_to(reference / filename)
    config = out / "mrtrix.conf"
    config.write_text(
        "RealignTransform: false\nNIfTIUseSform: true\nNIfTIAutoLoadJSON: false\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME", "FREESURFER_HOME", "FS_LICENSE")
    }
    binary_dir = args.reference_bin.resolve(strict=True)
    env.update(
        PATH=str(binary_dir) + ":" + env["PATH"],
        CUDA_VISIBLE_DEVICES="",
        MRTRIX_CONFIGFILE=str(config),
        MRTRIX_RNG_SEED="1",
        MRTRIX_NTHREADS="2",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        TMPDIR=str(out),
    )
    times = {}

    def cmd(phase, tool, *opts, n=threads):
        binary = binary_dir / tool
        assert sha(binary) == proof["binaries"][tool]
        command = [str(binary), *map(str, opts), "-nthreads", str(n)]
        with (out / (phase + ".log")).open("w") as log:
            start = time.perf_counter()
            subprocess.run(
                command,
                check=True,
                cwd=out,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            times[phase] = time.perf_counter() - start

    track_and_connect(cmd, inp["atlas_dwi"])
    assert "10000 seeds" in (out / "track.log").read_text()
    tracks = len(nib.streamlines.load(out / "tracks.tck").tractogram.streamlines)
    save(
        out / "final.json",
        dict(
            case=i,
            seed=1,
            seeds=10000,
            steps=times,
            host=binding["host"],
            binding=proof["binding"],
            track_count=tracks,
            artifacts={
                p.name: sha(p)
                for p in out.iterdir()
                if p.suffix in (".csv", ".txt", ".tck")
            },
        ),
    )


if __name__ == "__main__":
    args = parse(reference=True)
    for i in args.cases:
        repeat(args, i)
