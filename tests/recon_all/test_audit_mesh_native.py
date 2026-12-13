"""No GPU, repository install, or real subject directory is required."""
import importlib.util
import json
from pathlib import Path
import unittest

TOOL = Path(__file__).resolve().parents[2] / "tools/audit_mesh_native.py"
SPEC = importlib.util.spec_from_file_location("audit_native", TOOL)
native = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(native)
ROOT = "/private/job"
SUB = ROOT + "/runs/v15/sub-test"
T1 = ROOT + "/data/input.nii.gz"
MESH, WEIGHTS = ROOT + "/assets/mesh", ROOT + "/assets/weights"
KW = dict(cwd=ROOT, t1=T1, subject_dir=SUB, assets_dir=MESH, weights_dir=WEIGHTS)
READ = "O_RDONLY|O_CLOEXEC"
WRITE = "O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC"


def opened(path, flags=READ, actual=None):
    return f'42 openat(AT_FDCWD<{ROOT}>, "{path}", {flags}) = 3<{actual or path}>'


def valid():
    rows = ['42 execve("/usr/bin/python3", ["python3", "-m", '
            '"fnit.recon_all.mesh_recon_gpu"], 0x1 /* 4 vars */) = 0',
            opened("data/input.nii.gz", actual=T1)]
    for key in native.catalogue():
        rows.append(opened((MESH if key in native.MESH else WEIGHTS) + "/" + key))
    return rows + [opened(SUB + "/mri/orig.mgz", WRITE), opened(SUB + "/mri/orig.mgz"),
                   opened(SUB + "/mesh_report.json", WRITE)]


class TestNativeTrace(unittest.TestCase):
    def test_valid_trace(self):
        rows = valid() + [
            'open("/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3</etc/ld.so.cache>',
            'openat(AT_FDCWD, "/missing/libc.so", O_RDONLY) = -1 ENOENT (No such file)',
            opened("/usr/local/lib/python3.12/site-packages/nibabel/freesurfer/io.py"),
            opened("/dev/nvidia0", "O_RDWR", "/dev/nvidia0<char 195:0>"),
            opened(ROOT + "/envs/triton/cache/kernel.so"),
            opened(ROOT + "/workspaces/recon_gpu/src/fnit/recon_all/mesh_recon_gpu.py"),
            '13 execve("/usr/bin/gcc-13", ["gcc", "example.c"], 0x2) = 0',
            '14 execveat(3</usr/local/bin>, "ptxas", ["ptxas"], 0x2, 0) = 0',
            '15 execveat(4</usr/bin/ld>, "", ["ld"], 0x2, AT_EMPTY_PATH) = 0',
            '--- SIGCHLD {si_code=CLD_EXITED} ---',
        ]
        report = native.audit(rows, **KW)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["assets_read"], 114)
        self.assertEqual(report["executables"], {"python3": 1, "gcc-13": 1, "ptxas": 1, "ld": 1})
        self.assertNotIn(ROOT, json.dumps(report))

    def test_interleaved_relative_paths(self):
        rows = valid() + [
            f'[pid  40] openat(3<{SUB}/mri>, "orig.mgz", <unfinished ...>',
            f'43 openat2(AT_FDCWD<{ROOT}>, "data/input.nii.gz", <unfinished ...>',
            '42 creat("runs/v15/sub-test/new.txt", 0666) = 5<' + SUB + '/new.txt>',
            f'43 <... openat2 resumed>{{flags=O_RDONLY, resolve=0}}, 24) = 4<{T1}>',
            f'[pid 40] <... openat resumed> O_RDONLY) = 6<{SUB}/mri/orig.mgz>',
            f'44 openat(AT_FDCWD, "data/\\151nput.nii.gz", O_RDONLY) = 3<{T1}>',
        ]
        report = native.audit(rows, **KW)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["open_counts"]["t1"], 3)

    def test_forbidden_input_and_escape(self):
        for path in [ROOT + "/reference/sub/surf/lh.white", ROOT + "/runs/v14/aseg.mgz",
                     SUB + "/../sub-other/file", SUB + "/../sub-test2/output",
                     ROOT + "/data/other.nii.gz", MESH + "/new.npz", WEIGHTS + "/unknown",
                     "/tmp/subject.nii.gz", "/tmp/reference/label.txt",
                     "/usr/local/freesurfer/bin/mri_convert", "/tmp/subject/stats/lh.aparc.stats",
                     "/elsewhere/other", ROOT + "/envs/other/analysis.mgz"]:
            with self.subTest(path=path):
                report = native.audit(valid() + [opened(path)], **KW)
                self.assertFalse(report["passed"])
                self.assertNotIn(path, json.dumps(report))
        for path in (T1, SUB + "/mri/orig.mgz", MESH + "/meshnet.safetensors"):
            self.assertFalse(native.audit(
                valid() + [opened(path, actual=ROOT + "/reference/hidden")], **KW)["passed"])

    def test_only_new_run_outputs_are_accepted(self):
        self.assertFalse(native.audit(valid() + [opened(SUB + "/mri/norm.mgz")], **KW)["passed"])
        self.assertFalse(native.audit(valid() + [opened(T1, WRITE)], **KW)["passed"])
        self.assertFalse(native.audit(valid() + [opened(MESH + "/meshnet.safetensors", WRITE)],
                                      **KW)["passed"])
        src = SUB + "/surf/lh.sphere.reg"
        alias = SUB + "/surf/lh.fsaverage.sphere.reg"
        report = native.audit(valid() + [opened(src, WRITE), opened(alias, actual=src)], **KW)
        self.assertTrue(report["passed"], report)

    def test_external_executables_and_runtime_overrides(self):
        for exe in ("recon-all", "mri_convert", "mris_register", "fslmaths", "unapproved"):
            report = native.audit(valid() + [f'5 execve("/usr/bin/{exe}", ["{exe}"], 0x0) = 0'], **KW)
            self.assertFalse(report["passed"])
            self.assertEqual(report["executables"][exe], 1)
        rows = valid() + [opened("/external/python3.12/os.py")]
        self.assertFalse(native.audit(rows, **KW)["passed"])
        self.assertTrue(native.audit(rows, **KW, runtime_root=["/external"])["passed"])
        rows.append(opened("/external/runs/prior/data.txt"))
        self.assertFalse(native.audit(rows, **KW, runtime_root=["/external"])["passed"])

    def test_torch_quantization_reference_is_code_only(self):
        package = "/usr/local/lib/python3.12/dist-packages/torch/ao/nn/quantized/reference"
        cache = ROOT + "/envs/pycache" + package
        rows = valid() + [opened(package, "O_RDONLY|O_DIRECTORY"),
                          opened(package + "/modules", "O_RDONLY|O_DIRECTORY"),
                          opened(package + "/__init__.py"),
                          opened(cache + "/modules/conv.cpython-312.pyc"),
                          opened(cache + "/modules/linear.cpython-312.pyc.12345", WRITE)]
        self.assertTrue(native.audit(rows, **KW)["passed"])
        for path in (package + "/raw.mgz", cache + "/modules/aseg.stats",
                     package + "/subject/report.py", ROOT + "/reference" + package + "/a.py",
                     "/tmp" + package + "/modules/conv.py", cache + "/modules/data.json"):
            self.assertFalse(native.audit(rows + [opened(path)], **KW)["passed"], path)

    def test_only_interpreter_file_probe(self):
        probe = ('853061 execve("/usr/bin/file", ["file", "-b", "/usr/bin/python3.12"], '
                 '0x7ff7b18e6560 /* 33 vars */) = 0')
        report = native.audit(valid() + [probe], **KW)
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["executables"]["file"], 1)
        for command in (probe.replace("/usr/bin/file", "/tmp/file"),
                        probe.replace("-b", "-f"),
                        probe.replace("/usr/bin/python3.12", "/tmp/python3.12"),
                        probe.replace("python3.12", "python3.12.mgz"),
                        probe.replace('"],', '", "extra"],')):
            self.assertFalse(native.audit(valid() + [command], **KW)["passed"], command)

    def test_incomplete_malformed_or_truncated_trace(self):
        rows = valid()
        for incomplete in ([], rows[1:], rows[:1] + rows[2:], rows[:2] + rows[3:], rows[:-1],
                           rows + ['44 openat(AT_FDCWD, "foo", O_RDONLY <unfinished ...>'],
                           rows + ['44 <... openat resumed>) = 3</usr/foo>'],
                           rows + ['open("a", O_RDONLY) = 3'],
                           rows + ['open("a"..., O_RDONLY) = 3</usr/a>'],
                           rows + ['23 openat(3, "a", O_RDONLY) = 4</usr/lib/a>']):
            self.assertFalse(native.audit(incomplete, **KW)["passed"])


if __name__ == "__main__":
    unittest.main()
