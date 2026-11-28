"""Compare both hemispheres of every documented fsaverage/fsLR density pair.

Run in the FNIT environment. All paths on the command line are input resources,
scratch storage or the public JSON destination. No input images are published.
"""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import nibabel as nib
import numpy as np

from fnit import FNIT_convert_space
from fnit._release_assets import release_asset_metadata
from fnit.space_assets import HCP_FILES


FSAVERAGE = {"3k": "fsaverage4", "10k": "fsaverage5",
             "41k": "fsaverage6", "164k": "fsaverage"}
FSLR = ("32k", "59k", "164k")
VERTICES = {"3k": 2562, "10k": 10242, "41k": 40962, "32k": 32492,
            "59k": 59292, "164k": 163842}
HEMIS = ("L", "R")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_provenance():
    implementation = Path(inspect.getsourcefile(FNIT_convert_space))
    data = implementation.read_bytes().replace(b"\r\n", b"\n")
    blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    cpuinfo = Path("/proc/cpuinfo")
    cpu = next((line.partition(":")[2].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")), "unknown") if cpuinfo.exists() else platform.machine()
    return {"space_conversion_git_blob_lf": hashlib.sha1(blob).hexdigest(),
            "space_conversion_sha256_lf": hashlib.sha256(data).hexdigest(),
            "cpu": cpu, "python": platform.python_version(),
            "nibabel": nib.__version__, "numpy": np.__version__}


def verify_resources(assets):
    for relative, digest in HCP_FILES.items():
        path = assets / "hcp_2017" / relative
        if sha256(path) != digest:
            raise ValueError(f"Unexpected asset checksum: {relative}")
        entry = release_asset_metadata(digest)
        if entry is None or entry["size"] != path.stat().st_size:
            raise ValueError(f"Asset absent or wrong size in release catalog: {relative}")


def atlas_files(assets, space, density, hemi):
    atlas = assets / "hcp_2017" / "resample_fsaverage"
    if space == "fsaverage":
        template = FSAVERAGE[density]
        sphere = f"{template}_std_sphere.{hemi}.{density}_fsavg_{hemi}.surf.gii"
        area = f"{template}.{hemi}.midthickness_va_avg.{density}_fsavg_{hemi}.shape.gii"
    else:
        sphere = f"fs_LR-deformed_to-fsaverage.{hemi}.sphere.{density}_fs_LR.surf.gii"
        area = f"fs_LR.{hemi}.midthickness_va_avg.{density}_fs_LR.shape.gii"
    return atlas / sphere, atlas / area


def native_fslr_sphere(assets, density, hemi):
    filename = (f"fsaverage.{hemi}_LR.spherical_std.164k_fs_LR.surf.gii"
                if density == "164k" else f"{hemi}.sphere.{density}_fs_LR.surf.gii")
    return assets / "hcp_2017" / filename


def resample(wb, is_label, source, target, source_sphere, target_sphere, source_area, target_area):
    operation = "-label-resample" if is_label else "-metric-resample"
    subprocess.run([wb, operation, source, source_sphere, target_sphere, "ADAP_BARY_AREA",
                    target, "-area-metrics", source_area, target_area], check=True,
                   stdout=subprocess.DEVNULL)


def read_desikan(annotation, destination):
    labels, colors, names = nib.freesurfer.read_annot(annotation)
    labels[labels == -1] = 0
    image = nib.gifti.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray(labels.astype(np.int32), intent="NIFTI_INTENT_LABEL")])
    for index, (color, name) in enumerate(zip(colors, names)):
        red, green, blue, transparency = color[:4] / 255
        entry = nib.gifti.GiftiLabel(index, red, green, blue, 1 - transparency)
        entry.label = name.decode("utf-8")
        image.labeltable.labels.append(entry)
    nib.save(image, destination)


def prepare_labels(args, scratch):
    labels = {}
    inputs = {}
    for density, subject in FSAVERAGE.items():
        for hemi, side in zip(HEMIS, ("lh", "rh")):
            annotation = args.freesurfer_subjects / subject / "label" / f"{side}.aparc.annot"
            inputs[f"{subject}/{side}.aparc.annot"] = sha256(annotation)
            path = scratch / f"{hemi}.fsaverage.{density}.label.gii"
            read_desikan(annotation, path)
            labels["fsaverage", density, hemi] = path
    inputs[args.schaefer_dlabel.name] = sha256(args.schaefer_dlabel)
    for hemi, cortex in zip(HEMIS, ("CORTEX_LEFT", "CORTEX_RIGHT")):
        source = scratch / f"{hemi}.fsLR.32k.label.gii"
        subprocess.run([args.wb, "-cifti-separate", args.schaefer_dlabel, "COLUMN",
                        "-label", cortex, source], check=True, stdout=subprocess.DEVNULL)
        labels["fsLR", "32k", hemi] = source
        for density in ("59k", "164k"):
            target = scratch / f"{hemi}.fsLR.{density}.label.gii"
            resample(args.wb, True, source, target, native_fslr_sphere(args.assets, "32k", hemi),
                     native_fslr_sphere(args.assets, density, hemi),
                     atlas_files(args.assets, "fsLR", "32k", hemi)[1],
                     atlas_files(args.assets, "fsLR", density, hemi)[1])
            labels["fsLR", density, hemi] = target
    return labels, inputs


def table_signature(image):
    return sorted((entry.key, entry.label, tuple(entry.rgba)) for entry in image.labeltable.labels)


def compare_vertex_maps(candidate, reference, expected_vertices, is_label):
    computed, original = nib.load(candidate), nib.load(reference)
    if len(computed.darrays) != 1 or len(original.darrays) != 1:
        raise ValueError("Expected one map in each hemisphere")
    left, right = computed.darrays[0], original.darrays[0]
    a, b = left.data, right.data
    if a.shape != (expected_vertices,) or a.shape != b.shape:
        raise ValueError("Unexpected target vertex count")
    if not np.isfinite(a).all() or np.ptp(b) == 0:
        raise ValueError("Nonfinite output or constant reference map")
    result = {"vertices": len(a), "mismatched_vertices": int(np.count_nonzero(a != b)),
              "max_abs_error": float(np.max(np.abs(a.astype(np.float64) - b))),
              "same_dtype_and_intent": bool(a.dtype == b.dtype and left.intent == right.intent)}
    if is_label:
        result["distinct_label_ids"] = int(np.unique(a).size)
        result["same_label_names_and_rgba"] = table_signature(computed) == table_signature(original)
    return result


def run_case(args, scratch, label_inputs, from_space, from_den, to_space, to_den, is_label):
    start_space = [atlas_files(args.assets, from_space, from_den, h) for h in HEMIS]
    end_space = [atlas_files(args.assets, to_space, to_den, h) for h in HEMIS]
    sources = tuple(label_inputs[from_space, from_den, h] if is_label else start_space[i][1]
                    for i, h in enumerate(HEMIS))
    numbered = {"3k": "fsaverage4", "10k": "fsaverage5", "41k": "fsaverage6", "164k": "fsaverage7"}
    def public_args(space, density):
        if args.numbered_fsaverage and space == "fsaverage":
            return numbered[density], None
        return space, density
    source_name, source_density = public_args(from_space, from_den)
    target_name, target_density = public_args(to_space, to_den)
    start = time.perf_counter()
    converted = FNIT_convert_space(source=sources, source_space=source_name, target_space=target_name,
                                  source_density=source_density, target_density=target_density, device="cpu",
                                  label=is_label, assets_dir=args.assets, output_dir=scratch / "fnit",
                                  wb_command=args.wb)
    fnit_seconds = time.perf_counter() - start
    hemispheres = []
    original_seconds = []
    for i, hemi in enumerate(HEMIS):
        target = scratch / f"{hemi}.original.{'label' if is_label else 'func'}.gii"
        start = time.perf_counter()
        resample(args.wb, is_label, sources[i], target, start_space[i][0], end_space[i][0],
                 start_space[i][1], end_space[i][1])
        original_seconds.append(round(time.perf_counter() - start, 4))
        hemispheres.append(compare_vertex_maps(converted[i], target, VERTICES[to_den], is_label))
    return {"source": [from_space, from_den], "target": [to_space, to_den],
            "map": "label" if is_label else "metric", "hemispheres_L_R": hemispheres,
            "fnit_api_seconds": round(fnit_seconds, 4), "original_hemi_seconds_L_R": original_seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--freesurfer-subjects", required=True, type=Path)
    parser.add_argument("--schaefer-dlabel", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--wb", default="wb_command")
    parser.add_argument("--numbered-fsaverage", action="store_true",
                        help="Use fsaverage4/5/6/7 without an explicit density in the FNIT calls.")
    parser.add_argument("--fsaverage-density", choices=FSAVERAGE,
                        help="Restrict both directions to this fsaverage density.")
    parser.add_argument("--fslr-density", choices=FSLR,
                        help="Restrict both directions to this fsLR density.")
    args = parser.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        parser.error("Run with OMP_NUM_THREADS=1 to time both hemispheres sequentially.")
    for directory in (args.json.parent, args.scratch):
        directory.mkdir(parents=True, exist_ok=True)
    verify_resources(args.assets)
    version = subprocess.check_output([args.wb, "-version"], text=True)
    report = {"runtime": source_provenance(),
              "workbench": next(line for line in version.splitlines() if line.startswith("Version:")),
              "hcp_assets_verified_size_and_sha256": len(HCP_FILES),
              "timing": "One serial run per pair on a shared host, OMP_NUM_THREADS=1. FNIT Python API includes reading, mapping, writing; direct Workbench wall times per hemisphere. Inputs prepared before timing.",
              "numbered_fsaverage_api": args.numbered_fsaverage,
              "metric_source": "HCP group-average midthickness vertex area for the input space and density",
              "label_source": "FreeSurfer Desikan-Killiany lh/rh.aparc.annot in each native fsaverage density; Schaefer fsLR32k .dlabel.nii separated with Workbench, then resampled within fsLR for 59k/164k.",
              "cases": []}
    with tempfile.TemporaryDirectory(dir=args.scratch) as temporary:
        scratch = Path(temporary)
        labels, inputs = prepare_labels(args, scratch)
        report["label_input_sha256"] = inputs
        fsaverage_densities = [args.fsaverage_density] if args.fsaverage_density else FSAVERAGE
        fslr_densities = [args.fslr_density] if args.fslr_density else FSLR
        for source, target, from_densities, to_densities in (
                ("fsaverage", "fsLR", fsaverage_densities, fslr_densities),
                ("fsLR", "fsaverage", fslr_densities, fsaverage_densities)):
            for from_den in from_densities:
                for to_den in to_densities:
                    for is_label in (False, True):
                        case = run_case(args, scratch, labels, source, from_den, target, to_den, is_label)
                        report["cases"].append(case)
                        partial = args.json.with_suffix(".partial.json")
                        partial.write_text(json.dumps(report, indent=2) + "\n")
                        print(source, from_den, target, to_den, case["map"], flush=True)
    report["all_equal"] = all(
        hemi["mismatched_vertices"] == 0 and hemi["same_dtype_and_intent"]
        and hemi.get("same_label_names_and_rgba", True)
        for case in report["cases"] for hemi in case["hemispheres_L_R"])
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    args.json.with_suffix(".partial.json").unlink()
    if not report["all_equal"]:
        raise SystemExit("Found differences from the corresponding reference calculation.")


if __name__ == "__main__":
    main()
