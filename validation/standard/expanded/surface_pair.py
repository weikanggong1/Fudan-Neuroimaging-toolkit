"""Audit same-input surface execution and compare time series without interpolation."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import socket
from statistics import median

import nibabel as nib
import numpy as np

if __package__:
    from . import surface_native as native
else:
    import surface_native as native

digest, read, require, write = native.digest, native.read, native.require, native.write
VOLUME_SOURCE = "046dad5566827997536b32d23af60b9fb3fe4a2da10fceb435de34bf1d77832b"
DEFAULT_SOURCE = Path(__file__).resolve().parents[3] / "src/fnit"


def fingerprint(source):
    """Recompute the same Python tree digest as standard.run.provenance."""
    require((source / "fmri/surface_pipeline.py").is_file(), "Expected src/fnit source tree")
    h = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        h.update(str(path.relative_to(source)).encode() + b"\0" + digest(path).encode())
    return h.hexdigest()


def check_protocol(report):
    """Verify actual per-side workers, optimizer schedule and unchanged output policy."""
    shared = report["execution"]
    require(shared["cpu_threads"] == 2 and shared["hemispheres_parallel"] and
            shared["cuda_streams"] == 2, "Wrong MSMSulc parallelism")
    for h, _ in native.HEMIS:
        side = report[h]
        config = side["config"]
        require(side["cpu_threads"] == 1 and side["fold_repair"]["policy"] == "report" and
                not side["fold_repair"]["applied"], "Wrong hemisphere threads or repair")
        # Both tools accept a first-level 3 but evaluate Pearson in this protocol.
        require(config["simval"] == [3, 2, 2, 2] and config["iterations"] == [50, 10, 15, 15]
                and config["control_grid"] == [6, 2, 3, 4]
                and config["sampling_grid"] == config["data_grid"] == [6, 4, 5, 6]
                and config["regularization"] == [0, 10, 7.5, 7.5], "Wrong MSMSulc schedule")
        expected = {"affine_step_size": 0.01, "affine_gradient_spacing": 0.5,
                    "shear_modulus": 0.4, "bulk_modulus": 1.6, "strain_exponent": 2.0,
                    "regularization_exponent": 2.0}
        require(all(np.float32(config[k]) == np.float32(v) for k, v in expected.items()),
                "Different MSMSulc parameters")


def check_registration(out, right, qc):
    check_protocol(qc["MSM"]["Report"])
    msm = right["msm"]
    require(msm["config"] == digest(out / "sulc.cnf") == native.SINGLE_THREAD_CONFIG
            and msm["libraries"] == native.MSM_LIBRARIES, "Different newMSM build or settings")
    commands = read(out / "commands.json")
    for h, _ in native.HEMIS:
        log = out / f"{h}_newmsm.log"
        require(msm["logs"][h] == digest(log), "Modified registration log")
        native.verify_msm_log(log)
        argv, = [row["args"] for row in commands if row["step"] == h + "_newmsm"]
        mesh = Path(next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--refmesh="))).parent
        paths = native.msm_files(out, mesh, h)
        require(digest(argv[0]) == native.TOOLS["msm"] and
                argv[1:] == native.msm_args(paths, out / "sulc.cnf", out / h / "msm."),
                "Changed newMSM invocation")
        require(native.array_hashes(paths) == msm["arrays"][h] ==
                qc["MSM"]["InputArraysSHA256"][h], "Unequal registration input arrays")


def compare(x, y):
    """Include all values in absolute errors. Temporal r excludes constant series."""
    require(x.shape == y.shape and x.ndim == 2 and x.shape[0] == 184, "Wrong series shape")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Non-finite output")
    x = np.array(x, dtype=np.float64, copy=True)
    y = np.array(y, dtype=np.float64, copy=True)
    distance = np.abs(x - y)
    result = dict(series=x.shape[1], frames=len(x), unequal=int(np.count_nonzero(distance)),
                  mae=float(distance.mean()), rmse=float(np.sqrt(np.mean(distance**2))),
                  max_abs=float(distance.max()))
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    xx = np.einsum("ij,ij->j", x, x)
    yy = np.einsum("ij,ij->j", y, y)
    xy = np.einsum("ij,ij->j", x, y)
    valid = (xx > 0) & (yy > 0)
    require(valid.any(), "Undefined temporal correlations")
    corr = np.clip(xy[valid] / np.sqrt(xx[valid] * yy[valid]), -1, 1)
    result.update(temporal_n=int(valid.sum()), constant_excluded=int((~valid).sum()),
                  temporal_r_median=float(np.median(corr)),
                  temporal_r_mean=float(corr.mean()), temporal_r_p05=float(np.percentile(corr, 5)),
                  centered_r=float(xy.sum() / np.sqrt(xx.sum() * yy.sum())))
    return result


def ordered_cifti(candidate, reference):
    """Require a bijection of named vertex/voxel coordinates. Never resample."""
    left, right = nib.load(candidate), nib.load(reference)
    require(left.shape == right.shape == (184, 91282), "Wrong CIFTI dimensions")
    tc, tr = left.header.get_axis(0), right.header.get_axis(0)
    require(tc == tr and tc.unit == "SECOND" and tc.start == 0 and tc.step == 2.5, "Time axis")
    axes = [obj.header.get_axis(1) for obj in (left, right)]
    a, b = axes
    require(a.nvertices == b.nvertices and a.volume_shape == b.volume_shape
            and np.allclose(a.affine, b.affine, rtol=0, atol=1e-5), "Incompatible brain-model grids")
    require(len(set(a.name)) == 21, "Missing CIFTI structures")

    def keymap(axis):
        keys = [(str(name), int(vert), *map(int, voxel))
                for name, vert, voxel in zip(axis.name, axis.vertex, axis.voxel)]
        result = dict(zip(keys, range(len(keys))))
        require(len(result) == len(keys), "Repeated grayordinate")
        return result

    ca, rb = map(keymap, axes)
    require(ca.keys() == rb.keys(), "Nonmatching CIFTI anatomy")
    order = np.asarray([rb[key] for key in ca])
    return (np.asarray(left.dataobj), np.asarray(right.dataobj)[:, order], a,
            int(np.count_nonzero(order != np.arange(len(order)))))


def coordinates(path):
    shape, triangles = [a.data for a in nib.load(path).darrays[:2]]
    require(np.isfinite(shape).all() and shape.shape[1] == 3 and triangles.shape[1] == 3,
            "Bad registered sphere")
    return shape.astype(np.float64), triangles


def metric(path):
    result = np.stack([a.data for a in nib.load(path).darrays])
    require(result.shape == (184, 32492) and np.isfinite(result).all(), "Bad cortical metric")
    return result


def pair(a):
    sub = a.subject
    out = a.reference / sub
    cand = a.candidate / sub
    require(not cand.samefile(out), "Self-comparison")
    left = read(cand / "candidate.json")
    right = read(out / "reference.json")
    v = a.volume / sub
    manifest = read(v / "candidate.json")
    require(left["subject"] == right["subject"] == manifest["subject"] == sub, "Wrong subject")
    require(left["volume"] == right["volume"] == digest(v / "candidate.json")
            and left["volume_s"] == manifest["fnit_s"], "Different volume run")
    tree = fingerprint(getattr(a, "source", DEFAULT_SOURCE))
    require(left["gpu"] == "NVIDIA H200" and 0 < left["allocated"] <= 20_000_000_000
            and left["source_sha256"] == tree and left["script"] == digest(Path(__file__).with_name("surface.py"))
            and left["config"] == native.CONFIG and left["variables"]["OMP_NUM_THREADS"] == "2"
            and left["variables"]["MKL_NUM_THREADS"] == left["variables"]["OPENBLAS_NUM_THREADS"] == "1",
            "Wrong FNIT snapshot, environment or device")
    ve = read(a.volume / "environment.json")
    require(ve["host"] == left["host"] == right["host"] == socket.gethostname()
            and ve["source_sha256"] in (VOLUME_SOURCE, tree), "Different machine or source")
    require(right["tools"] == native.TOOLS and right["tools"]["wb"] == left["wb"]
            and right["config"] == native.CONFIG and right["dseg"] == native.DSEG,
            "Unexpected native command or template")
    require(right["commands"] == digest(out / "commands.json")
            and right["script"] == digest(native.__file__), "Changed reference driver or commands")
    require(all(math.isfinite(t) and t > 0 for t in (left["fnit_s"], right["seconds"])),
            "Invalid clock")
    require(0 <= right["seconds"] - sum(right["stages"][s + "_wall"]
            for s in ("prepare", "register", "project", "cifti")) < 5, "Native stage times")
    require(left["stages"]["automatic_volume"] == 0, "Upstream processing in surface timing")
    require(set(right["outputs"]) == {"L.func.gii", "R.func.gii", "reference.dtseries.nii",
            "L/msm.sphere.reg.surf.gii", "R/msm.sphere.reg.surf.gii"}, "Wrong output contract")
    for name, sha in right["outputs"].items():
        require(digest(out / name) == sha, "Changed native result " + name)
    targets = {}
    pattern = dict(left="*hemi-L*desc-preproc_bold.func.gii",
                   right="*hemi-R*desc-preproc_bold.func.gii", dtseries="*.dtseries.nii",
                   qc_report="*den-91k*report.json", metadata="*den-91k*bold.json")
    for key, match in pattern.items():
        targets[key], = (cand / "derivatives").rglob(match)
        require(digest(targets[key]) == left["outputs"][key], "Changed candidate " + key)
    qc = read(targets["qc_report"])
    require(qc["Registration"] in {"MSMSulc-HOCR-FastPD", "MSMSulc-HOCR-BinaryPrimalDual"} and
            qc["Coverage"]["execution"] == {"parallel": True, "cpu_threads": 2} and
            not qc["VolumePrerequisite"]["Executed"] and qc["VolumePrerequisite"]["Reused"],
            "Wrong upstream or surface settings")
    check_registration(out, right, qc)
    require(np.array_equal(qc["Geometry"]["FsnativeToT1wWorldAffine"], np.eye(4)),
            "A non-identity fsnative transform requires a different reference protocol")
    request = qc["Reconstruction"]["request"]
    t1 = sub + "_ses-test_T1w.nii.gz"
    require(request["backend"] == "provided" and
            request["source_sha256"] == manifest["inputs"][t1], "Anatomical provenance")
    expected = {k: digest(p) for k, p in native.volume_inputs(a.volume, sub).items()}
    expected["orig.mgz"] = request["provided"]["files"]["mri/orig.mgz"]["sha256"]
    for h, hemi in native.HEMIS:
        for kind in native.SURFACES:
            name = hemi + "." + kind
            expected[name] = (qc["Geometry"]["MidthicknessSource"][h]["SHA256"]
                              if kind == "graymid" else
                              request["provided"]["files"]["surf/" + name]["sha256"])
        for field, asset in (("reference_sphere", f"fsaverage.{h}_LR.spherical_std.164k_fs_LR.surf.gii"),
                             ("reference_sulc", f"{h}.refsulc.164k_fs_LR.shape.gii")):
            require(qc["MSM"]["InputsSHA256"][h][field] == right["atlas"][asset],
                    "Different atlas inputs")
    require(expected == right["inputs"], "Mismatch in surface geometry, morphometry or BOLD")
    for key, name in (("left", "L.func.gii"), ("right", "R.func.gii"),
                      ("dtseries", "reference.dtseries.nii")):
        require(not targets[key].samefile(out / name), "Shared output " + name)
    ca, rb, axis, moved = ordered_cifti(targets["dtseries"], out / "reference.dtseries.nii")
    cortex = axis.vertex >= 0
    require(int(cortex.sum()) == 59412, "Incorrect cortical support")
    scores = dict(full=compare(ca, rb), cortex=compare(ca[:, cortex], rb[:, cortex]),
                  subcortex=compare(ca[:, ~cortex], rb[:, ~cortex]))
    require(scores["subcortex"]["unequal"] == 0, "Mismatch in fixed subcortical signal")
    for h, key in (("L", "left"), ("R", "right")):
        x, y = metric(targets[key]), metric(out / f"{h}.func.gii")
        select = axis.name == "CIFTI_STRUCTURE_CORTEX_" + key.upper()
        require(np.array_equal(x[:, axis.vertex[select]], ca[:, select])
                and np.array_equal(y[:, axis.vertex[select]], rb[:, select]),
                "Mismatch of CIFTI and surface series")
        scores[h] = compare(x, y)
        scores[h + "_roi"] = compare(ca[:, select], rb[:, select])
        sphere, = (cand / "derivatives").rglob(f"*hemi-{h}*desc-preprocReg_sphere.surf.gii")
        require(digest(sphere) == qc["RegisteredSpheres"][h]["SHA256"] and
                qc["RegisteredSpheres"][h]["EstimatedHere"], "Invalid registration output")
        native_sphere = out / h / "msm.sphere.reg.surf.gii"
        require(not sphere.samefile(native_sphere), "Shared fitted sphere")
        p, t = coordinates(sphere)
        q, u = coordinates(native_sphere)
        require(p.shape == q.shape and np.array_equal(t, u), "Sphere topology")
        mm = np.linalg.norm(p - q, axis=1)
        scores[h + "_sphere"] = dict(n=len(mm), different=int(np.count_nonzero(mm)),
                                       mean_mm=float(mm.mean()),
                                       max_mm=float(mm.max()), p95_mm=float(np.percentile(mm, 95)))
    row = dict(subject=sub, status="paired", reference_s=right["seconds"], fnit_s=left["fnit_s"],
               ratio=right["seconds"] / left["fnit_s"], metrics=scores,
               candidate_source=left["source_sha256"], candidate_driver=left["script"],
               candidate_receipt=digest(cand / "candidate.json"), reference_receipt=digest(out / "reference.json"),
               candidate_outputs=left["outputs"], reference_outputs=right["outputs"],
               reference_tools=right["tools"], volume_receipt=right["volume"],
               reference_driver=right["script"], scorer=digest(__file__),
               reordered_grayordinates=moved, reference_stages=right["stages"],
               candidate_stages=left["stages"], peak_allocated=left["allocated"],
               registration=right["msm"], registration_threads_per_hemisphere=1,
               orientation_qc=qc["OrientationQC"]["final_native"]["status"])
    write(out / "paired.json", row)
    print("paired", sub, row["fnit_s"], row["reference_s"], row["ratio"], scores["cortex"])


def report(root):
    rows = [read(p) for p in sorted(root.glob("sub-*/paired.json"))]
    require(rows and len(rows) == len({r["subject"] for r in rows}), "Missing or duplicate cases")
    for key in ("candidate_source", "candidate_driver", "reference_driver", "scorer"):
        require(len({r[key] for r in rows}) == 1, "Mixed implementations")
    med = {k: median(r[k] for r in rows) for k in ("reference_s", "fnit_s", "ratio")}
    med["metrics"] = {key: {m: median(row["metrics"][key][m] for row in rows)
                       for m in rows[0]["metrics"][key]} for key in rows[0]["metrics"]}
    output = dict(verified=len(rows), expected=10, complete=len(rows) == 10, median=med, rows=rows)
    write(root / "verified.json", output)
    print("subjects", len(rows), med["reference_s"], med["fnit_s"], med["ratio"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--volume", type=Path)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="Frozen candidate src/fnit tree, defaults to the current checkout")
    parser.add_argument("--subject", choices=[f"sub-{i:02}" for i in range(1, 11)])
    args = parser.parse_args()
    if args.subject:
        if not args.candidate or not args.volume:
            parser.error("--candidate and --volume are required when pairing one subject")
        require(not (args.reference / args.subject / "paired.json").exists(), "Already scored")
        pair(args)
    report(args.reference)

