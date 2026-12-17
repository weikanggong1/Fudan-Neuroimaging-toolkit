"""Read ten existing paired C-only MSMAll runs and emit one aggregate JSON to stdout."""
import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch


# Only explicit local input paths are read. Never execute a recorded command.
INPUTS = {
    "inmesh": "source.sphere.gii", "refmesh": "reference.sphere.gii",
    "indata": "source_features.func.gii", "refdata": "reference_features.func.gii",
    "inweight": "source_weights.func.gii", "refweight": "reference_weights.func.gii",
}
SCHEDULE = {
    "simval": [2], "iterations": [10], "control_grid": [2],
    "sampling_grid": [4], "data_grid": [4], "regularization": [1e-5],
    "shear_modulus": .4, "bulk_modulus": 1.6,
    "strain_exponent": 2., "regularization_exponent": 2.,
}
REFERENCE_OPTIONS = {
    "--simval=2", "--it=10", "--CPgrid=2", "--SGgrid=4", "--datagrid=4",
    "--lambda=0.00001", "--opt=DISCRETE", "--dopt=HOCR", "--VN", "--rescaleL",
    "--triclique", "--regoption=3", "--regexp=2", "--k_exponent=2",
    "--bulkmod=1.6", "--shearmod=0.4", "--sigma_in=0", "--sigma_ref=0", "--numthreads=1",
}


class InvalidRun(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidRun(message)


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def positive(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            "Missing or invalid time or allocation")
    return float(value)


def geometry(path, device):
    image = nib.load(path)
    require(isinstance(image, nib.GiftiImage), "Expected a GIFTI surface")
    points, faces = image.agg_data("pointset"), image.agg_data("triangle")
    require(isinstance(points, np.ndarray) and points.shape == (32492, 3)
            and points.dtype.kind == "f" and points.itemsize == 4, "Expected 32k float32 vertices")
    require(isinstance(faces, np.ndarray) and faces.shape == (64980, 3)
            and faces.dtype.kind in "iu", "Invalid 32k triangle table")
    xyz = torch.as_tensor(points.astype(np.float64), device=device)
    tri = torch.as_tensor(faces.astype(np.int64), device=device)
    require(torch.isfinite(xyz).all() and (xyz.norm(dim=1) > 0).all(), "Invalid sphere coordinates")
    require(tri.min() >= 0 and tri.max() < len(xyz), "Invalid vertex indices")
    return xyz, tri


def orientation(xyz, tri):
    a, b, c = xyz[tri].unbind(1)
    return (torch.linalg.cross(b-a, c-a) * a).sum(1)


def check_run(native, reference, folder, side, source):
    info = read(source / "features.json")
    require(info["modalities"] == "C" and info["feature_columns"] == 21,
            "Expected C-only maps with 21 channels")
    require(native["feature_count"] == 21 and native["weighted_cost"] is True,
            "Expected 21 weighted channels")
    for key, target in SCHEDULE.items():
        actual = native["config"][key]
        require(np.shape(actual) == np.shape(target)
                and np.allclose(actual, target, atol=0, rtol=1e-7), "Unexpected FNIT schedule")
    require(native["cpu_threads"] == 3, "Unexpected FNIT CPU budget")
    files = reference["inputs"]
    require(set(files) == set(INPUTS), "Expected six matched inputs, without an initial transform")
    for key, name in INPUTS.items():
        require(digest(source/name) == files[key], "Feature, weight or input sphere checksum mismatch")
    conf = folder / f"{side}.matched.cnf"
    if not conf.is_file():
        conf = folder / "matched.cnf"
    require(digest(conf) == reference["config_sha256"], "Reference configuration checksum mismatch")
    options = conf.read_text(encoding="utf-8").split()
    require(len(options) == len(REFERENCE_OPTIONS) and set(options) == REFERENCE_OPTIONS,
            "Unexpected reference configuration")
    require(digest(folder/f"{side}.sphere.reg.surf.gii") == reference["sphere_sha256"],
            "Reference sphere checksum mismatch")


def statistics_of(values):
    return dict(total=math.fsum(values), mean=statistics.mean(values),
                median=statistics.median(values), minimum=min(values), maximum=max(values))


def distances(values):
    pooled = torch.cat(values)
    return dict(mean=pooled.mean().item(), p95=torch.quantile(pooled, .95).item(),
                maximum=pooled.max().item())


@torch.no_grad()
def evaluate(runs, features, device="cuda:0"):
    """Return aggregate geometry and existing runtime measurements, without running either solver."""
    runs, features = Path(runs), Path(features)
    cases = sorted(path for path in runs.glob("case*") if path.is_dir())
    require(len(cases) == 10, "Exactly ten paired run directories required")
    # Match by input content, not by lexical case order or an absolute path from a log.
    sources = {}
    for left in features.glob("*/feature_prep/L/source_features.func.gii"):
        key = digest(left)
        require(key not in sources, "Ambiguous duplicate feature set")
        sources[key] = left.parent.parent
    require(len(sources) == 10, "Exactly ten distinct prepared feature sets required")
    chords, angles, native_times, reference_times, peaks = [], [], [], [], []
    native_folds = reference_folds = mismatched_folds = 0
    total_faces = identical = 0
    binaries = set()
    for case in cases:
        native_root, reference_root = case/"native", case/"oracle"
        report = read(native_root/"registration_report.json")
        require(report["execution"]["hemispheres_parallel"] is False
                and report["execution"]["cuda_streams"] == 1, "Unexpected execution mode")
        peaks.append(positive(report["execution"]["peak_allocated_gb"]))
        key = read(reference_root/"L.json")["inputs"]["indata"]
        require(key in sources, "Missing or reused feature set")
        source = sources.pop(key)
        native_seconds = reference_seconds = 0.
        for side in "LR":
            native, reference = report[side], read(reference_root/f"{side}.json")
            check_run(native, reference, reference_root, side, source/side)
            binaries.add(reference["oracle_sha256"])
            native_seconds += positive(native["seconds"])
            reference_seconds += positive(reference["seconds"])
            x, tri = geometry(source/side/INPUTS["inmesh"], device)
            a, af = geometry(native_root/f"{side}.sphere.MSMAll.native.surf.gii", device)
            b, bf = geometry(reference_root/f"{side}.sphere.reg.surf.gii", device)
            require(torch.equal(af, tri) and torch.equal(bf, tri), "Different ordered triangle tables")
            total_faces += len(tri)
            initial = orientation(x, tri)
            require((initial != 0).all(), "Degenerate input face")
            folded_a = orientation(a, tri)*initial <= 0
            folded_b = orientation(b, tri)*initial <= 0
            count = int(folded_a.sum())
            require(count == native["folded_output_faces"], "FNIT folded face count changed")
            native_folds += count
            reference_folds += int(folded_b.sum())
            mismatched_folds += int((folded_a ^ folded_b).sum())
            identical += int(torch.equal(a, b))
            chords.append((a-b).norm(dim=1))
            unit = (a/a.norm(dim=1, keepdim=True) - b/b.norm(dim=1, keepdim=True))
            angles.append(torch.rad2deg(2*torch.asin((unit.norm(dim=1)*.5).clamp(0, 1))))
        native_times.append(native_seconds)
        reference_times.append(reference_seconds)
    require(len(binaries) == 1, "Mixed reference builds")
    native_total = math.fsum(native_times)
    reference_total = math.fsum(reference_times)
    return dict(scope="C-only weighted MSMAll, existing 21-column inputs, one level",
                schedule=SCHEDULE, cases=len(cases), hemispheres=len(chords),
                vertices=sum(len(c) for c in chords), faces=total_faces,
                exact_float32_hemispheres=identical, same_ordered_faces=True,
                chord_sphere_units=distances(chords), angular_degrees=distances(angles),
                folded_faces=dict(fnit=native_folds, reference=reference_folds,
                                  discordant=mismatched_folds),
                recorded_seconds_per_bilateral_case=dict(
                    fnit=statistics_of(native_times), reference=statistics_of(reference_times)),
                reference_over_fnit_recorded_seconds=reference_total/native_total,
                peak_fnit_cuda_allocated_GB=max(peaks),
                execution=dict(fnit_cpu_threads=3, reference_cpu_threads=1,
                               parallel_hemispheres=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", help="Use cuda:0 or explicitly request cpu for scoring")
    args = parser.parse_args()
    try:
        answer = evaluate(args.runs, args.features, args.device)
    except InvalidRun as error:
        sys.exit(str(error))
    except (KeyError, OSError, ValueError, TypeError, RuntimeError, nib.filebasedimages.ImageFileError) as error:
        sys.exit(f"Could not validate inputs or scoring device ({type(error).__name__})")
    print(json.dumps(answer, ensure_ascii=False, allow_nan=False, indent=2))
