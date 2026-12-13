"""Derive a GPU-first reference from the frozen 20261002 scripts. No FNIT imports."""

from pathlib import Path
import hashlib
import sys
import shutil

source, output = map(Path, sys.argv[1:3])
for path, expected_hash in (
    (
        "benchmark_official.py",
        "2f152d537d79a603ab4516b7379c9500712b648e12eb21255d1cc408a7ed37f7",
    ),
    (
        "run_official_mmorf.py",
        "d2ac6a40c65b01775107d7dc553185130827d42669343c2a0ff9a4c7a5a8469f",
    ),
):
    if hashlib.sha256((source / path).read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Unexpected original driver source: " + path)
output.mkdir(exist_ok=False)


def change(s, p, r):
    if s.count(p) != 1:
        raise ValueError(f"Unexpected legacy driver: {p}")
    return s.replace(p, r)


helper = Path(__file__).resolve().parent.parent / "gpu_reference.py"
shutil.copyfile(helper, output / "gpu_reference.py")
loader = """
import runpy
run_gpu = runpy.run_path(str(Path(__file__).with_name("gpu_reference.py")))["run_gpu"]
"""
s = (source / "benchmark_official.py").read_text()
s = change(s, '"eddy_cuda10.2", "dtifit"', '"eddy_cuda", "dtifit"')
s = change(
    s,
    '    if arguments.registration_backend == "mmorf":\n        binaries["mmorf"] = fsl_bin / "mmorf"',
    """
    if arguments.registration_backend != "tbss" or not arguments.synthstrip_gpu or arguments.brain_extractor != "synthstrip":
        raise ValueError("Use raw TBSS with GPU SynthStrip and EDDY before the separate MMORF reference")
    if arguments.gpu_lock or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("The reference assigns a locked GPU to each CUDA subprocess")
    binaries["eddy_cuda"] = Path(os.environ["FNIT_EDDY_CUDA"])
""",
)
s = change(
    s,
    'arguments.amico_runner, arguments.fsl_dir / "etc/fslversion"',
    "arguments.amico_runner",
)
start = s.index("    version = (arguments.fsl_dir")
end = s.index("    for path in binaries.values():", start)
s = (
    s[:start]
    + """    expected = {
        "eddy_cuda":"7776ee201ef3a9827b5ccb5c8b70159b26faef9605d179791390075735d6b29b",
        "topup":"0d8ce02a76b99a9d882723e0b6a619b9aa9ab27c786e24910f1c8421903a888a",
        "dtifit":"5daab302fe5cd058e2818ac1c7e49614c1065224dc84d7cd685fd072125f7eb4",
        "fnirt":"d08c80d7d0c1acd36b8fc918b86b3d9abf103c4416127e76b8a199139a6bcc79",
        "flirt":"36f248e35fda52012190f08606f5f53b5f3f5afd31f3ba837ef8bf5b23a4cb52",
        "applywarp":"f6e0198e501af495e604357d636739c3b42a9fe1d8630e8141e19665e8507a62"}
    for name, value in expected.items():
        if sha256_file(binaries[name])!=value: raise ValueError("Unexpected reference binary "+name)
    version = "mixed CPU/CUDA components, eddy_cuda 2602.0, topup 2203.5, fdt 2603.0, fnirt 2203.2, flirt 2111.4"
"""
    + s[end:]
)
s = change(s, "class ReferenceRun:", loader + "\nclass ReferenceRun:")
s = change(
    s,
    "independent FSL 6.0.7.4 and Python AMICO 2.0.3 raw AP/PA chain",
    "independent FSL including CUDA EDDY, GPU SynthStrip and Python AMICO 2.0.3 raw AP/PA chain",
)
s = change(s, 'fsl_bin / "eddy_cuda10.2",', 'binaries["eddy_cuda"], "diffusion",')
s = change(
    s,
    "run.run([sys.executable, arguments.amico_runner,",
    'run.run([os.environ["FNIT_AMICO_PYTHON"], "-I", "-B", arguments.amico_runner,',
)
s = change(
    s,
    "        with self.gpu_slot(gpu) as queue_seconds:",
    """
        if gpu:
            step = {"step": name, "program": Path(command[0]).name, "uses_gpu": True}
            self.commands.append(step)
            with (self.logs / f"{label}.log").open("w") as log:
                code = run_gpu(command, self.output_dir, self.environment, log, step)
            self.gpu_queue_seconds += step["gpu_queue_seconds"]
            if code:
                raise RuntimeError(f"reference command {name} failed with exit code {code}")
            return
        with self.gpu_slot(gpu) as queue_seconds:""",
)
s = change(
    s,
    '"shared_gpu_lock_enabled": arguments.gpu_lock is not None',
    '"shared_gpu_lock_enabled": True',
)
s = change(
    s,
    "native EDDY and whole MMORF child share flock with FNIT; queue wait is excluded from subprocess seconds and reported separately from stage/root wall times",
    "per-command H200 flock for GPU SynthStrip and EDDY, queue wait excluded from subprocess times",
)
s = change(
    s,
    '        with run.stage("eddy"):',
    """        (arguments.output_dir / "pre_eddy.json").write_text(json.dumps(dict(choices=report['choices'],stages=run.stages,steps=run.commands)))
        with run.stage("eddy"):""",
)
s = change(
    s,
    '        with run.stage("shell_selection_and_dtifit"):',
    """        (arguments.output_dir / "post_eddy.json").write_text(json.dumps(dict(stages=run.stages,steps=run.commands)))
        with run.stage("shell_selection_and_dtifit"):""",
)
s = change(
    s,
    '        if arguments.registration_backend == "tbss":\n            with run.stage("FA_preprocessing_and_weight"):',
    """        (arguments.output_dir / "native_ready.json").write_text(json.dumps(dict(stages=run.stages,steps=run.commands)))
        if arguments.registration_backend == "tbss":
            with run.stage("FA_preprocessing_and_weight"):""",
)
(output / "raw.py").write_text(s)
s = (source / "run_official_mmorf.py").read_text()
s = change(s, "class Runner:", loader + "\nclass Runner:")
s = change(
    s,
    '    binaries = {name: arguments.fsl_dir / "bin" / name for name in ("flirt", "mmorf", "applywarp")}',
    '    binaries = {name: arguments.fsl_dir / "bin" / name for name in ("flirt", "applywarp")}\n'
    '    binaries["mmorf"] = Path(os.environ["FNIT_MMORF_CUDA"])',
)
s = change(
    s,
    "a52229d1d44fb56c841432cff2a170a64714ca4fa7fe25e72dec835a91df1ce6",
    "91a0481ee0b4210d5466bb1f840aa8b1598d80a5f7436fa5d5a5c1f2ae93be06",
)
s = change(s, "pinned FSL mmorf GPU binary", "pinned FSL mmorf_cuda binary")
s = change(s, "original CPU SynthStrip T1", "original GPU SynthStrip T1")
s = change(s, '"device": "cpu"', '"device": "cuda"')
s = change(
    s, '"MMORF": "0.3.2", "MMORF_source_commit": MMORF_COMMIT', '"MMORF": "CUDA 1.0.1"'
)
s = change(
    s,
    'arguments.threads], name="synthstrip_T1")',
    'arguments.threads, "-g"], name="synthstrip_T1", monitor_cuda=True)',
)
# Use the same process-bound GPU observations for the official T1 and MMORF steps.
start = s.index(
    "        started = time.perf_counter()", s.index("    def run(self, arguments")
)
end = s.index("        self.save()", start)
s = (
    s[:start]
    + """        with (self.output_dir / f"{name}.log").open("wb") as log:
            if monitor_cuda:
                code = run_gpu(arguments, self.output_dir, self.environment, log, step)
            else:
                started = time.perf_counter()
                code = subprocess.call(arguments, stdout=log, stderr=subprocess.STDOUT,
                                       env=self.environment, cwd=self.output_dir)
                step["seconds"] = time.perf_counter() - started
        step["exit_code"] = code
"""
    + s[end:]
)
(output / "registration.py").write_text(s)
