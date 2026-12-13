"""Offline audit of a Linux strace capture of one extended FNIT mesh run."""
from __future__ import annotations

import argparse
from collections import Counter
import codecs
import hashlib
import json
from pathlib import Path
import posixpath as pp
import re

MANIFEST = (Path(__file__).resolve().parents[1] /
            "validation/recon_all/optimizations/20261213_h200_compat/asset-sha256.json")
# Pin the logical catalogue independently of line endings and JSON whitespace.
CATALOGUE_SHA256 = "eb40e0ab9caadc9d3ce04c288a4ad63af3b6b0bcb3bca98e76e54735da7eabfb"
MESH = {"transunet3d.safetensors", "meshnet.safetensors", "fsaverage_ico.npz",
        "fsaverage_label_centroids.npz"}
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/proc", "/dev",
          "/sys", "/run", "/var/cache", "/var/lib", "/opt/conda", "/opt/nvidia",
          "/tmp", "/var/tmp", "/root/.cache", "/root/.triton", "/root/.nv",
          "/root/.config", "/root/.local/lib")
# Tools invoked by Python and CUDA JITs. Record all execs, including approved ones.
PROGRAM = re.compile(
    r"(?:python(?:\d+(?:\.\d+)*)?(?:[dm])?|(?:[\w.]+-)*(?:cc|gcc|g\+\+|c\+\+|clang"
    r"(?:\+\+)?|as|ld(?:\.bfd|\.lld)?|ar|nm|strip|objdump)(?:-\d+)?|cc1plus|cc1|"
    r"collect2|lto-wrapper|ninja|ptxas(?:-blackwell)?|nvcc|nvlink|fatbinary|cicc|"
    r"nvidia-smi|ldconfig(?:\.real)?|uname|which|sh|dash|bash|env|readlink|"
    r"realpath|dirname|basename|cat|grep|sed|awk|head|tail|cut|tr|wc|lscpu|"
    r"getconf|pkg-config)")
ANALYSIS = re.compile(
    r"\.(?:nii(?:\.gz)?|mgz|mgh|mnc|gca|gcs|annot|label|ctab|lta|xfm|stats|"
    r"curv|sulc|sphere(?:\.reg)?|white|pial|inflated|smoothwm|thickness|"
    r"gii|trk|tck|mif|img|hdr|npy|npz|h5|hdf5|pt|pth\.tar|safetensors|"
    r"pointset|mat|tri|tiff?)$|(?:^|/)(?:lh|rh)\.", re.I)
BLOCK = re.compile(r"(?:^|/)(?:reference|references|runs|subjects|freesurfer(?:-[\d.]+)?|"
                   r"fsl|afni|mrtrix3|spm12|nipype|dipy|fmriprep)(?:/|$)", re.I)
TORCH_REFERENCE = re.compile(
    r"/usr/local/lib/python3\.\d+/dist-packages/torch/ao/nn/quantized/reference"
    r"(?:/modules)?(?:/__pycache__)?")
PY_MODULE = re.compile(r"[a-zA-Z_]\w*\.(?:py|cpython-\d+(?:\.opt-\d+)?\.pyc(?:\.\d+)?)")
# Python's platform probe. Never approve arbitrary invocations of file.
FILE_PROBE = re.compile(
    r'execve\("/usr/bin/file",\s*\["file",\s*"-b",\s*"/usr/bin/python3(?:\.\d+)?"\],')
PID = re.compile(r"^(?:(?:\[pid\s+(\d+)\]|(\d+))\s+)?(.*)$")
START = re.compile(r"^(openat2?|open|creat|execveat|execve)\(")
RESUME = re.compile(r"^<\.\.\. (\w+) resumed>(.*)$")
ARG = re.compile(r'(?:(AT_FDCWD|-?\d+)(?:<([^>]*)>)?,\s*)?"((?:[^"\\]|\\.)*)"(?=,|\))')
RESULT = re.compile(r"\)\s+=\s+(-?\d+)(?:<(.*)>)?(?:\s+.*)?$")


def _decode(raw):
    # strace escapes bytes with C-style octal and hex sequences.
    return codecs.escape_decode(raw.encode("utf-8", "surrogateescape"))[0].decode(
        "utf-8", "surrogateescape")


def _norm(path):
    return "/" + pp.normpath(path).lstrip("/")


def _under(path, root):
    return path == root or path.startswith(root + "/")


def _call(line, cwd):
    start = START.match(line)
    if not start:
        raise ValueError("unknown call")
    name = start[1]
    arg = ARG.match(line, start.end())
    match = RESULT.search(line)
    if not arg or not match:
        raise ValueError("truncated record")
    descriptor, base, quoted = arg.groups()
    pathname = _decode(quoted)
    if not pp.isabs(pathname):
        parent = _decode(base) if base else cwd
        if not pp.isabs(parent) or (not base and descriptor not in (None, "AT_FDCWD")):
            raise ValueError("unresolved dirfd")
        pathname = pp.join(parent, pathname)
    path = _norm(pathname)
    flags = line[arg.end():match.start()]
    is_exec = name.startswith("exec")
    success = int(match[1]) >= 0
    actual = path
    if success and not is_exec:
        if not match[2] or not match[2].startswith("/"):
            raise ValueError("use strace -yy")
        # Device nodes can be printed as /dev/nvidia0<char 195:0>.
        resolved = re.sub(r"<(?:char|block) [^>]*>$", "", match[2])
        actual = _norm(_decode(resolved.removesuffix(" (deleted)")))
    write = name == "creat" or bool(re.search(r"\bO_(?:WRONLY|RDWR|CREAT|TRUNC|APPEND)\b", flags))
    create = name == "creat" or "O_TRUNC" in flags or "O_CREAT" in flags and "O_EXCL" in flags
    return path, actual, is_exec, success, write, create, "O_DIRECTORY" in flags


def catalogue(manifest=MANIFEST):
    data = json.loads(Path(manifest).read_bytes())
    dig = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    if dig != CATALOGUE_SHA256:
        raise ValueError("unexpected static resource catalogue")
    return data


def audit(lines, *, cwd, t1, subject_dir, assets_dir, weights_dir,
          runtime_root=(), manifest=MANIFEST):
    """Process the stream without exposing trace paths or command arguments."""
    cwd = str(cwd)
    if not pp.isabs(cwd):
        raise ValueError("cwd must be absolute")
    cwd = _norm(cwd)

    def abs_path(p):
        return _norm(pp.join(cwd, str(p)))

    t1, root, mesh, weights = map(abs_path, (t1, subject_dir, assets_dir, weights_dir))
    if ("/" in (root, mesh, weights, cwd) or root == cwd or _under(t1, root)
            or any(_under(root, a) or _under(a, root) for a in (mesh, weights))):
        raise ValueError("invalid or overlapping roots")
    sources = {pp.join(mesh if k in MESH else weights, k): k for k in catalogue(manifest)}
    runtime = tuple(map(abs_path, ("envs", "workspaces/recon_gpu/src", *runtime_root)))
    if "/" in runtime or cwd in runtime:
        raise ValueError("runtime root is too broad")
    seen, created, pending = set(), set(), {}
    counts, commands, failures = Counter(), Counter(), Counter()
    samples = []

    def fail(number, reason):
        failures[reason] += 1
        if len(samples) < 32:
            samples.append({"line": number, "reason": reason})

    def kind(path, directory):
        if path == t1:
            return "t1"
        if path in sources:
            return "asset"
        if _under(path, root):
            return "output"
        if directory and path in (cwd, mesh, weights):
            return "directory"
        # PyTorch's quantization implementation uses a package named reference.
        # Match the installation or its mirrored bytecode cache, never a suffix
        # of a subject directory. Data and unrelated subdirectories stay blocked.
        module = path.removeprefix(cwd + "/envs/pycache")
        if TORCH_REFERENCE.fullmatch(module if directory else pp.dirname(module)):
            if directory or PY_MODULE.fullmatch(pp.basename(module)):
                return "runtime"
        if BLOCK.search(path) or ANALYSIS.search(path):
            # nibabel.freesurfer is the Python file-format implementation.
            if "/nibabel/freesurfer/" not in path and not path.endswith("/nibabel/freesurfer"):
                return "blocked"
            if ANALYSIS.search(path):
                return "blocked"
        if any(_under(path, a) for a in (mesh, weights, cwd+"/data", cwd+"/archive")):
            return "blocked"
        if any(_under(path, a) for a in runtime):
            return "runtime"
        # An experiment under /tmp must not inherit /tmp's runtime permission.
        if not _under(path, cwd) and any(_under(path, a) for a in SYSTEM):
            return "runtime"
        return "other"

    def inspect(line, number):
        path, actual, is_exec, success, write, create, directory = _call(line, cwd)
        a, b = kind(path, directory), kind(actual, directory)
        if not success:
            counts["failed_syscalls"] += 1
            if a == "blocked":
                fail(number, "forbidden_attempt")
            return
        if is_exec:
            program = pp.basename(path)
            commands[program] += 1
            if a != "runtime" or not (PROGRAM.fullmatch(program) or FILE_PROBE.match(line)):
                fail(number, "unapproved_executable")
            return
        if a in ("blocked", "other") or b in ("blocked", "other"):
            fail(number, "forbidden_path" if "blocked" in (a, b) else "unclassified_path")
            return
        if a != b or (a in ("asset", "t1") and actual != path):
            fail(number, "unexpected_descriptor_target")
            return
        if a in ("asset", "t1") and write:
            fail(number, "modified_input")
            return
        if a == "output" and not directory:
            if create:
                created.add(actual)
            if actual not in created:
                fail(number, "output_before_creation")
                return
        if a == "asset":
            seen.add(sources[path])
        counts[a] += 1

    for number, raw in enumerate(lines, 1):
        first, second, line = PID.match(raw.strip()).groups()
        pid = first or second or "main"
        if not line or line.startswith(("--- ", "+++ ")):
            continue
        if line.endswith("<unfinished ...>"):
            if pid in pending or not START.match(line):
                fail(number, "invalid_unfinished")
            pending[pid] = (number, line.removesuffix("<unfinished ...>").rstrip())
            continue
        resumed = RESUME.match(line)
        if resumed:
            if pid not in pending:
                fail(number, "orphan_resume")
                continue
            number, prefix = pending.pop(pid)
            if not prefix.startswith(resumed[1] + "("):
                fail(number, "mismatched_resume")
                continue
            line = prefix + resumed[2]
        try:
            inspect(line, number)
        except (ValueError, UnicodeError, OverflowError):
            fail(number, "unparsed_record")
    for number, _ in pending.values():
        fail(number, "incomplete_record")
    if not any(re.fullmatch(r"python(?:\d+(?:\.\d+)*)?[dm]?", x) for x in commands):
        fail(0, "no_python_exec")
    if not counts["t1"]:
        fail(0, "no_t1_read")
    if len(seen) != len(sources):
        fail(0, "incomplete_static_assets")
    if root + "/mesh_report.json" not in created:
        fail(0, "no_new_mesh_report")
    return {"passed": not failures, "open_counts": dict(counts),
            "executables": dict(sorted(commands.items())), "created_files": len(created),
            "assets_expected": len(sources), "assets_read": len(seen),
            "manifest_sha256": CATALOGUE_SHA256,
            "violations": dict(failures), "examples": samples}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    for option in ("cwd", "t1", "subject-dir", "assets-dir", "weights-dir"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--runtime-root", action="append", default=[])
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    trace, output = args.pop("trace"), args.pop("output")
    with trace.open(encoding="utf-8", errors="surrogateescape") as stream:
        result = audit(stream, **args)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
