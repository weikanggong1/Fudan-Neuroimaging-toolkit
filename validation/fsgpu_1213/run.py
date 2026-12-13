"""Time standalone FreeSurfer 8.2.0 references under an exclusive GPU lock."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from . import JOBS, command, digest, validate_receipt


@contextmanager
def gpu_slot(gpu, timeout, *, large_wmh=False):
    """Serialize with the other benchmark processes and skip busy devices."""
    if gpu < 0 or timeout <= 0:
        raise ValueError("Expected a physical GPU number and a positive timeout")

    def check():
        result = subprocess.check_output([
            "nvidia-smi", "-i", str(gpu),
            "--query-gpu=name,uuid,utilization.gpu,memory.free",
            "--format=csv,noheader,nounits",
        ], text=True)
        name, uuid, busy, free = (x.strip() for x in result.split(","))
        if name != "NVIDIA H200":
            raise RuntimeError("Expected an NVIDIA H200")
        minimum = 81920 if large_wmh else 32000
        if int(busy) >= 24 or int(free) < minimum:
            return None
        if large_wmh:
            active = subprocess.check_output([
                "nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ], text=True)
            if active.strip():
                return None
        return uuid, int(free), int(busy)

    deadline = time.monotonic() + timeout
    with Path(f"/tmp/fnit-gpu-{gpu}.lock").open("a") as handle:
        while time.monotonic() < deadline:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(3)
                continue
            try:
                first = check()
                if first:
                    time.sleep(1.4)
                    second = check()
                    if second and second[0] == first[0]:
                        yield first, second
                        return
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            time.sleep(3)
    raise TimeoutError("No idle H200 within the queue timeout")


def run_reference(args, subject, name):
    def t1(s):
        return args.data / s / "ses-test" / "anat" / f"{s}_ses-test_T1w.nii.gz"

    case = args.out / subject / name
    entry, framework, models = JOBS[name]
    fixed = t1("sub-02" if subject == "sub-01" else "sub-01")
    inputs = [digest(t1(subject))]
    if name == "FNIT_SynthMorph":
        inputs.append(digest(fixed))
    argv = command(name, t1(subject), fixed)
    fs = args.fs
    script = fs / "python" / "scripts" / entry
    if name == "FNIT_WMHSynthSeg":
        script = fs / "python" / "packages" / "WMHSynthSeg" / "inference.py"
    wrapper = Path(__file__).with_name("gpu.py").resolve()
    interpreter = args.torch_python if framework == "torch" else args.tf_python
    cmd = [str(interpreter), str(wrapper), str(script), framework, *argv[1:]]
    record = dict(
        function=name, subject=subject, inputs=inputs, argv=argv, cmd=cmd,
        executable=digest(fs / "bin" / entry), script=digest(script), wrapper=digest(wrapper),
        models={model: digest(fs / "models" / model) for model in models},
        host=platform.node(), version=(fs / "build-stamp.txt").read_text().strip(),
        reference_device="cuda", reference_gpu="NVIDIA H200",
    )
    if "8.2.0" not in record["version"]:
        raise ValueError("Expected FreeSurfer 8.2.0")
    env = dict(os.environ, FREESURFER_HOME=str(fs), PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="4",
               TF_NUM_INTEROP_THREADS="1", TF_NUM_INTRAOP_THREADS="4",
               TF_CPP_MIN_LOG_LEVEL="0")
    extra = args.torch_path if framework == "torch" else None
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [extra, str(fs / "python/packages")]))
    if framework == "tensorflow" and args.tf_libs:
        env["LD_LIBRARY_PATH"] = args.tf_libs
    large_wmh = args.wmh_reference_48gib and name == "FNIT_WMHSynthSeg"
    env.pop("FNIT_WMH_REFERENCE_48GIB", None)
    if large_wmh:
        env["FNIT_WMH_REFERENCE_48GIB"] = "1"
    with gpu_slot(args.gpu, args.wait, large_wmh=large_wmh) as samples:
        uuid = samples[0][0]
        free = [sample[1] for sample in samples]
        if large_wmh:
            record.update(gpu_uuid_samples=[sample[0] for sample in samples],
                          utilization_samples=[sample[2] for sample in samples],
                          no_active_compute=True)
        record.update(reference_limit_bytes=48 * 2**30 if large_wmh else 20_000_000_000,
                      free_mib_samples=free)
        env["CUDA_VISIBLE_DEVICES"] = uuid
        case.mkdir(parents=True, exist_ok=False)
        log = case / "reference.log"
        with log.open("w") as stream:
            start = time.perf_counter()
            proc = subprocess.run(cmd, env=env, cwd=case, timeout=args.timeout,
                                  stdout=stream, stderr=subprocess.STDOUT)
            seconds = time.perf_counter() - start
    if proc.returncode:
        record.update(gpu_uuid=uuid, seconds=seconds, returncode=proc.returncode, log=digest(log))
        (case / "failed.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        raise RuntimeError(f"{name} exited with {proc.returncode}. See {log}")
    proof_path = case / "execution.json"
    proof = json.loads(proof_path.read_text())
    if framework == "tensorflow":
        with log.open(errors="replace") as stream:
            proof["conv3d"] = sum("Conv3D" in line and "GPU:0" in line for line in stream)
        proof_path.write_text(json.dumps(proof, indent=2))
    record.update(gpu_uuid=uuid, seconds=seconds, returncode=0, log=digest(log),
                  output=digest(case / "native.nii.gz"), proof=proof)
    validate_receipt(record, name, subject, case)
    tmp = case / "timing.part"
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False))
    tmp.replace(case / "timing.json")
    print(subject, name, round(seconds, 3), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "out", "fs"):
        parser.add_argument("--" + flag, required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--function", choices=list(JOBS), nargs="+", default=list(JOBS))
    parser.add_argument("--subject", choices=[f"sub-{i:02d}" for i in range(1, 11)],
                        nargs="+", default=[f"sub-{i:02d}" for i in range(1, 11)])
    parser.add_argument("--torch-python", type=Path)
    parser.add_argument("--tf-python", type=Path)
    parser.add_argument("--torch-path", help="Extra modules for the dedicated CUDA PyTorch interpreter")
    parser.add_argument("--tf-libs", help="CUDA libraries for the FreeSurfer TensorFlow interpreter")
    parser.add_argument("--wmh-reference-48gib", action="store_true",
                        help="Permit only the official whole-volume WMH reference up to 48 GiB")
    parser.add_argument("--wait", type=int, default=3600)
    parser.add_argument("--timeout", type=int, default=1050)
    args = parser.parse_args(argv)
    if args.wmh_reference_48gib and "FNIT_WMHSynthSeg" not in args.function:
        parser.error("--wmh-reference-48gib requires FNIT_WMHSynthSeg")
    if args.timeout <= 0 or args.wait <= 0 or args.gpu < 0:
        parser.error("Use positive timeouts and a non-negative physical GPU index")
    if len(set(args.subject)) != len(args.subject) or len(set(args.function)) != len(args.function):
        parser.error("Duplicate subject or function")
    args.torch_python = args.torch_python or args.fs / "python/bin/python"
    args.tf_python = args.tf_python or args.fs / "python/bin/python"
    if any(not p.is_absolute() for p in (args.torch_python, args.tf_python)):
        parser.error("Use absolute interpreter paths")
    for subject in args.subject:
        for name in args.function:
            run_reference(args, subject, name)


if __name__ == "__main__":
    main()
