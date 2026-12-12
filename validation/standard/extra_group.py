"""Independent BWAS kernel check and optional prepared-cohort benchmarks."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from validation.standard.anatomy import digest
from validation.standard.inputs import foreground
from validation.standard.metrics import _continuous, _matched
from validation.standard.prepare_data import SUBJECTS, HASHES


SOURCE = "1b78a98efb04ae5c1b764b101ec434ed8c8277f815481ae0ca940ebd910323c2"


def _bold(data, subject):
    relative = (f"{subject}/ses-test/func/{subject}_ses-test_"
                "task-fingerfootlips_bold.nii.gz")
    path = data / relative
    if digest(path) != HASHES[relative]:
        raise ValueError(f"Unverified BOLD for {subject}")
    image = nib.load(path).get_fdata(dtype=np.float32)
    mask = foreground(image.mean(-1)) & (image.std(-1) > 0)
    indices = np.random.default_rng(0).choice(np.flatnonzero(mask), 512, replace=False)
    result = image[np.unravel_index(indices, mask.shape)].T.copy()
    if result.shape != (184, 512) or not np.isfinite(result).all():
        raise ValueError("Expected a finite 184 frame by 512 voxel matrix")
    return result


def bwas_kernel(data, source, repeats=5):
    """Compare per-scan correlations and Fisher transforms. No group inference."""
    from fnit.bwas import core
    from validation.bwas.benchmark_abide import load_original

    if digest(source) != SOURCE:
        raise ValueError("Unexpected BWAS_cpu.py, see the pinned reference in the guide")
    original, sha = load_original(source)
    if sha != SOURCE or repeats < 1:
        raise ValueError("Invalid reference or repetition count")

    def native(series):
        r = original["BWAS_correlation"](series, series)
        r[r > 0.9999] = 0
        return original["BWAS_fisher_z"](r)

    def candidate(series):
        # Same preprocessing as run_bwas before the cache, without disk I/O.
        values = series.copy()
        values -= values.mean(axis=0)
        values /= values.std(axis=0)
        return core._fisher_block([values], 0, 1, 0, 0, 512, 512, torch.device("cpu"),
                                  dtype=torch.float32).numpy().reshape(512, 512)

    index = np.triu_indices(512, 1)
    times = {"reference": native, "fnit": candidate}
    rows, pooled = [], []
    for i, subject in enumerate(SUBJECTS):
        matrix = _bold(data, subject)
        if i == 0:
            native(matrix)
            candidate(matrix)
        history = {k: [] for k in times}
        results = {}
        for trial in range(repeats):
            for key in list(times)[::(-1 if (trial + i) % 2 else 1)]:
                start = perf_counter()
                values = times[key](matrix)
                history[key].append(perf_counter() - start)
                sample = values[index]
                if not np.isfinite(sample).all():
                    raise ValueError("Non-finite Fisher transform")
                if key in results and not np.array_equal(sample, results[key]):
                    raise ValueError(f"Non-repeatable {key} result")
                results[key] = sample
        outputs = results["fnit"], results["reference"]
        pooled.append(outputs)
        rows.append(dict(subject=subject, sample_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
                         trials_s=history, scores=_continuous(*outputs),
                         **{k + "_s": median(v) for k, v in history.items()}))
    return dict(scope="BWAS within-scan Pearson correlation and Fisher transform only",
                subjects=len(rows), frames=184, voxels=512, edges_per_subject=len(index[0]),
                repeats=repeats, device="cpu", dtype="float32", torch_threads=torch.get_num_threads(),
                thread_env={k: os.environ.get(k) for k in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                torch_version=torch.__version__, numpy_version=np.__version__,
                reference_sha256=sha, core_sha256=digest(core.__file__), script_sha256=digest(__file__),
                reference_s=median(row["reference_s"] for row in rows),
                fnit_s=median(row["fnit_s"] for row in rows),
                scores=_continuous(*[np.concatenate(group) for group in zip(*pooled)]), rows=rows)


def _courses(path, supervised):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.reader(stream, delimiter="\t")
        header = next(table)
        rows = list(table)
    start = 2 if supervised else 1
    if not rows or len(header) <= start or any(len(row) != len(header) for row in rows):
        raise ValueError("Malformed component table")
    if supervised and header[1] != "split":
        raise ValueError("SuperBigFLICA requires an explicit split column")
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("Repeated subject ID")
    matrix = np.asarray([row[start:] for row in rows], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite courses")
    return [row[:start] for row in rows], matrix.T


def _binding(name, options):
    """Bind reference receipts to actual inputs, preserving modality order."""
    if name == "FNIT_bwas":
        from fnit.bwas.core import _inputs
        paths = [Path(options[k]) for k in ("participants_tsv", "mask_file")]
        scans, *_ = _inputs(Path(options["bids_root"]), *paths, options["phenotype"],
                            tuple(options["covariates"]))
        paths.extend(scans)
    else:
        paths = []
        if name == "FNIT_superbigflica":
            paths.append(Path(options["phenotypes_csv"]))
            if not options.get("split_column") or set(options["targets"].values()) != {"continuous"}:
                raise ValueError("Matched upstream comparisons require fixed splits and continuous targets")
        if not options["subjects"] or len(set(options["subjects"])) != len(options["subjects"]):
            raise ValueError("Expected a fixed list of unique subject IDs")
        for spec in options["modalities"].values():
            paths.append(Path(spec["mask"]))
            paths.extend(Path(options["subjects_root"]) / subject / spec["image"]
                         for subject in options["subjects"])
    content = json.dumps([name, options, [digest(path) for path in paths]], allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def prepared(config, folder, binding_only=False):
    """Evaluate one complete group API on separately prepared real data."""
    import fnit
    from validation.standard.metrics import compare

    name = config["function"]
    if name not in ("FNIT_bigflica", "FNIT_superbigflica", "FNIT_bwas"):
        raise ValueError("Unsupported group API")
    options = config["kwargs"].copy()
    binding = _binding(name, options)
    receipt = dict(function=name, binding_sha256=binding)
    if binding_only:
        return receipt
    reference = config.get("reference")
    if reference is not None:
        path = Path(reference["output"])
        if (reference["binding_sha256"] != binding or reference["sha256"] != digest(path)
                or not reference["software"] or not np.isfinite(reference["seconds"])
                or reference["seconds"] <= 0):
            raise ValueError("Mismatched or incomplete external reference receipt")
    bwas = name == "FNIT_bwas"
    output = folder / name
    output.mkdir(exist_ok=False)
    options["output_root" if bwas else "output_dir"] = output
    function = getattr(fnit, name)
    device = torch.device(options["device"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    result = function(**options)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    receipt.update(fnit_s=perf_counter() - start, device=str(device), paired=False)
    if bwas:
        candidate = result.ma_map
    else:
        candidate, = output.rglob("subj_course.tsv")
    receipt["candidate_sha256"] = digest(candidate)
    if reference is None:
        return receipt
    if bwas:
        scores = compare(candidate, path, "image")
    else:
        ids, course = _courses(candidate, name == "FNIT_superbigflica")
        ref_ids, ref_course = _courses(path, name == "FNIT_superbigflica")
        if ids != ref_ids or course.shape != ref_course.shape:
            raise ValueError("Subject order, split or component count mismatch")
        scores = _matched(course, ref_course)
    receipt.update(paired=True, scores=scores, reference_s=reference["seconds"],
                   reference=reference["software"], reference_sha256=reference["sha256"],
                   scope="MA map" if bwas else "subject courses")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data", type=Path, help="ds000114 root, BWAS kernel only")
    mode.add_argument("--config", type=Path, help="Prepared group API inputs as JSON")
    parser.add_argument("--source", type=Path, help="Pinned original BWAS_cpu.py")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--binding-only", action="store_true")
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    if args.summary.exists():
        raise FileExistsError(args.summary)
    if args.data is not None:
        if not args.source or args.binding_only:
            parser.error("--data requires --source and does not support --binding-only")
        result = bwas_kernel(args.data, args.source, args.repeats)
    else:
        result = prepared(json.loads(args.config.read_text()), args.summary.parent, args.binding_only)
    args.summary.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
