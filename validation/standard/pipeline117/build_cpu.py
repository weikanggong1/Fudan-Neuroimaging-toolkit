"""Derive a CPU reference from the frozen 20261002 scripts. No FNIT imports."""
from pathlib import Path
import hashlib
import sys
source, output = map(Path,sys.argv[1:3])
for path, expected_hash in (
        ("benchmark_official.py", "2f152d537d79a603ab4516b7379c9500712b648e12eb21255d1cc408a7ed37f7"),
        ("run_official_mmorf.py", "52de885b3fa836c268b25e11b9cf3b52e7e1544f00ba20e69a8a6b6e3e5d91cd")):
    if hashlib.sha256((source/path).read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Unexpected original driver source: " + path)
output.mkdir(exist_ok=False)
def change(s, p, r):
    if s.count(p)!=1: raise ValueError(f"Unexpected legacy driver: {p}")
    return s.replace(p,r)
s=(source/'benchmark_official.py').read_text()
s=change(s,'"eddy_cuda10.2", "dtifit"','"eddy_cpu", "dtifit"')
s=change(s,'arguments.amico_runner, arguments.fsl_dir / "etc/fslversion"','arguments.amico_runner')
start=s.index('    version = (arguments.fsl_dir')
end=s.index('    for path in binaries.values():', start)
s=s[:start]+'''    expected = {
        "eddy_cpu":"a1858f454d77e7869b829d9e84a3917fc782e27657d63511616e3c865a5ed577",
        "topup":"0d8ce02a76b99a9d882723e0b6a619b9aa9ab27c786e24910f1c8421903a888a",\x20
        "dtifit":"5daab302fe5cd058e2818ac1c7e49614c1065224dc84d7cd685fd072125f7eb4",
        "fnirt":"d08c80d7d0c1acd36b8fc918b86b3d9abf103c4416127e76b8a199139a6bcc79",
        "flirt":"36f248e35fda52012190f08606f5f53b5f3f5afd31f3ba837ef8bf5b23a4cb52",
        "applywarp":"f6e0198e501af495e604357d636739c3b42a9fe1d8630e8141e19665e8507a62"}
    for name, value in expected.items():
        if sha256_file(fsl_bin/name)!=value: raise ValueError("Unexpected reference binary "+name)
    version = "CPU components, eddy 2602.0, topup 2203.5, fdt 2603.0, fnirt 2203.2, flirt 2111.4"
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or arguments.synthstrip_gpu:
        raise ValueError("This comparison requires a CPU-only reference")
''' +s[end:]
s=change(s,'independent FSL 6.0.7.4 and Python AMICO 2.0.3 raw AP/PA chain','independent FSL CPU components and Python AMICO 2.0.3 raw AP/PA chain')
s=change(s,'fsl_bin / "eddy_cuda10.2",', 'fsl_bin / "eddy_cpu", "diffusion", f"--nthr={arguments.threads}",')
s=change(s,'name="eddy", gpu=True','name="eddy", gpu=False')
s=change(s,'name="MMORF", gpu=True','name="MMORF", gpu=False')
s=change(s,'binaries["mmorf"] = fsl_bin / "mmorf"','binaries["mmorf"] = fsl_bin / "mmorf_cpu"')
s=change(s,'run.run([sys.executable, arguments.amico_runner,', 'run.run([os.environ["FNIT_AMICO_PYTHON"], "-I", "-B", arguments.amico_runner,')
s=change(s,'        with run.stage("eddy"):', '''        (arguments.output_dir / "pre_eddy.json").write_text(json.dumps(dict(choices=report['choices'],stages=run.stages,steps=run.commands)))
        with run.stage("eddy"):''')
s=change(s,'        with run.stage("shell_selection_and_dtifit"):', '''        (arguments.output_dir / "post_eddy.json").write_text(json.dumps(dict(stages=run.stages,steps=run.commands)))
        with run.stage("shell_selection_and_dtifit"):''')
s=change(s,'        if arguments.registration_backend == "tbss":\n            with run.stage("FA_preprocessing_and_weight"):', '''        (arguments.output_dir / "native_ready.json").write_text(json.dumps(dict(stages=run.stages,steps=run.commands)))
        if arguments.registration_backend == "tbss":
            with run.stage("FA_preprocessing_and_weight"):''')
s=change(s,'native EDDY and whole MMORF child share flock with FNIT; queue wait is excluded from subprocess seconds and reported separately from stage/root wall times','CPU-only, separate processes with CUDA disabled')
(output/'cpu.py').write_text(s)
s=(source/'run_official_mmorf.py').read_text()
s=change(s,'arguments.fsl_dir / "bin" / name for name in ("flirt", "mmorf", "applywarp")',
         'arguments.fsl_dir / "bin" / ("mmorf_cpu" if name=="mmorf" else name) for name in ("flirt", "mmorf", "applywarp")')
s=change(s,'    grid = require_template_contract(','''    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or file_record(binaries["mmorf"])["sha256"] != "cebbd8abe1ba518aff9f2165305efd62515448dd810645efa3e64e1de47e06e0":
        raise ValueError("Wrong CPU MMORF environment")
    grid = require_template_contract(''')
s=change(s,'original GPU MMORF','original CPU MMORF')
s=change(s,'"MMORF": "0.3.2", "MMORF_source_commit": MMORF_COMMIT','"MMORF": "CPU 1.0.1"')
s=change(s,'runner.run_mmorf([binaries["mmorf"], "--config", config])','runner.run([binaries["mmorf"], "--config", config], name="mmorf")')
s=change(s,'runner.run([binaries["mmorf"], "--config", config], name="mmorf")',
         'runner.run([binaries["mmorf"], "--num_threads", str(arguments.threads), "--config", config], name="mmorf")')
# MMORF CPU 1.0.1 accepts NULL for disabled inputs and bias output. Its
# help text says NONE, which the input validator treats as a file name.
(output/'mmcpu8.py').write_text(s)
