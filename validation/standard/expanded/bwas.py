"""Dense CPU reference on a verified real-data crop, compared to the full FNIT BWAS API."""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from fnit import FNIT_bwas
from scipy import sparse, stats
from validation.bwas.benchmark_abide import load_original
from validation.standard.anatomy import digest
from validation.standard.extra_group import SOURCE, _binding
from validation.standard.run import provenance, write


def reference(f, root, maskfile, out, threshold):
    # Use the same component rule and primary CDT as the independent ABIDE validator.
    start = time.perf_counter()
    with (root / "participants.tsv").open() as fp:
        people = list(csv.DictReader(fp, delimiter="\t"))
    mask = nib.load(maskfile)
    inside = np.asanyarray(mask.dataobj) > 0
    ijk = np.column_stack(np.where(inside))
    n, v = len(people), len(ijk)
    if (n, v) != (32, 512):
        raise ValueError("Expected the ABIDE II KKI 32-person 512-voxel protocol")
    x = np.array([[float(t[k]) for k in ["case", "age", "sex"]] + [1] for t in people], np.float32)
    y = np.empty((n, v * v), np.float32)
    widths = []
    for i, t in enumerate(people):
        (file,) = (root / t["participant_id"]).glob("**/*desc-clean_bold.nii.gz")
        a = nib.load(file)
        if a.shape[:3] != mask.shape or not np.allclose(a.affine, mask.affine, atol=1e-4, rtol=0):
            raise ValueError("Inconsistent acquisition geometry")
        a = np.asarray(a.dataobj, np.float32)
        widths.append(np.mean(f["BWAS_est_fwhm"](a)))
        ts = a[inside].T.copy()
        ts = (ts - ts.mean(axis=0)) / ts.std(axis=0)
        r = f["BWAS_correlation"](ts, ts)
        r[r > 0.9999] = 0
        y[i] = f["BWAS_fisher_z"](r).reshape(-1)
    w = max(2.0, float(np.mean(widths)))
    beta = f["BWAS_regression_online1"](x, y, 0, n, np.zeros((x.shape[1], v * v), np.float32))
    sigma = f["BWAS_regression_online2"](x, y, 0, n, beta, np.zeros((1, v * v), np.float32))
    t = f["BWAS_regression_online3"](x, beta, sigma).reshape(v, v)
    z = stats.norm.ppf(stats.t.cdf(t, n - x.shape[1] - 1))
    if not np.isfinite(z[np.triu_indices(v, 1)]).all():
        raise ValueError("Nonfinite reference edge")
    i, j = np.where(np.triu(np.abs(z) > threshold, k=1))
    adj = f["BWAS_get_sparse_dismat"](ijk)
    joined = (adj[i].T[i] + adj[j].T[j]) == 2
    count, labels = sparse.csgraph.connected_components(joined, directed=False)
    sizes = np.bincount(labels)
    fwer = np.array(
        [
            f["BWAS_whole_brain_cluster_p"](v / np.sqrt(2), v / np.sqrt(2), threshold, k, [w] * 3)[
                0
            ]
            for k in sizes
        ]
    )
    fwer = fwer.reshape(len(sizes))
    if not np.isfinite(fwer).all():
        raise ValueError("Nonfinite cluster probability")
    keep = fwer[labels] < 0.05
    counts = np.zeros(mask.shape, np.float32)
    counts[inside] = np.bincount(np.r_[i[keep], j[keep]], minlength=v)
    nib.save(nib.Nifti1Image(counts, mask.affine), out / "ma.nii.gz")
    np.savez_compressed(out / "edges.npz", i=i, j=j, z=z[i, j], cluster=labels, sizes=sizes, p=fwer)
    return (
        time.perf_counter() - start,
        ijk,
        {(int(a), int(b)): z[a, b] for a, b in zip(i, j)},
        sizes,
        counts,
        w,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["data", "source", "out"]:
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    if digest(a.source) != SOURCE:
        raise ValueError("Unexpected upstream BWAS CPU SHA-256")
    orig, sh = load_original(a.source)
    (mask,) = a.data.glob("*analysis_mask.nii.gz")
    params = dict(
        bids_root=a.data,
        participants_tsv=a.data / "participants.tsv",
        mask_file=mask,
        phenotype="case",
        covariates=("age", "sex"),
        cdt=3.0,
        device="cuda:0",
        num_workers=1,
    )
    binding = _binding(
        "FNIT_bwas", {k: str(v) if isinstance(v, Path) else v for k, v in params.items()}
    )
    a.out.mkdir(parents=True, exist_ok=False)
    cpu, coords, ref, sizes, ma, width = reference(orig, a.data, mask, a.out, 3.0)
    print("CPU", cpu, len(ref), len(sizes), flush=True)
    torch.cuda.set_device(0)
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = FNIT_bwas(**params, output_root=a.out / "candidate")
    torch.cuda.synchronize()
    gpu = time.perf_counter() - start
    meta = json.loads(result.metadata.read_text())
    ids = {tuple(x): i for i, x in enumerate(coords)}
    with gzip.open(result.edges, "rt") as fp:
        cand = {}
        for t in csv.DictReader(fp, delimiter="\t"):
            ij = tuple(ids[tuple(int(t[f"voxel{k}_{ax}"]) for ax in "ijk")] for k in (1, 2))
            if ij in cand or not np.isfinite(float(t["z"])):
                raise ValueError("Invalid candidate edge")
            cand[ij] = float(t["z"])
    with result.clusters.open() as fp:
        group = sorted(int(t["edges"]) for t in csv.DictReader(fp, delimiter="\t"))
    image = nib.load(result.ma_map)
    if image.shape != ma.shape or not np.allclose(
        image.affine, nib.load(mask).affine, atol=1e-5, rtol=0
    ):
        raise ValueError("MA grid mismatch")
    both = set(cand) & set(ref)
    errs = [abs(cand[k] - ref[k]) for k in both]
    delta = abs(np.asarray(image.dataobj) - ma)
    out = dict(
        **provenance(),
        binding_sha256=binding,
        reference_sha256=sh,
        script_sha256=digest(__file__),
        dataset="ABIDE II KKI",
        subjects=32,
        voxels=512,
        cdt=3.0,
        gpu=torch.cuda.get_device_name(),
        fnit_s=gpu,
        reference_s=cpu,
        allocated=torch.cuda.max_memory_allocated(),
        device="cuda:0",
        scope="full FNIT group API vs upstream CPU numerical functions and independent dense driver",
        fnit_edges=len(cand),
        reference_edges=len(ref),
        edge_jaccard=len(both) / len(set(cand) | set(ref)) if cand or ref else 1.0,
        common_z_mae=float(np.mean(errs)) if errs else None,
        common_z_max=max(errs, default=None),
        clusters_equal=sorted(sizes.tolist()) == group,
        fnit_clusters=len(group),
        reference_clusters=len(sizes),
        reference_fwhm=width,
        fnit_fwhm=meta["FWHMInVoxels"],
        ma_max=float(delta.max()),
        ma_mae=float(delta.mean()),
        ma_unequal=int((delta != 0).sum()),
        nonzero_reference=int((ma != 0).sum()),
        fnit_map=digest(result.ma_map),
        reference_map=digest(a.out / "ma.nii.gz"),
    )
    write(a.out / "report.json", out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
