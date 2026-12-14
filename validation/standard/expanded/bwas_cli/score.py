"""Compare native BWAS statistics with the independent FNIT group API on the same host."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment


def require(condition, desc):
    if not condition:
        raise ValueError(desc)


def read(path):
    return json.loads(path.read_text())


def one(folder, pattern):
    (file,) = folder.glob(pattern)
    return file


def compare(original, run):
    reference = read(original / "reference.json")
    candidate = read(run / "candidate.json")
    require(
        reference.pop("node") == candidate.pop("node")
        and reference["binding"] == candidate["binding"],
        "input or host mismatch",
    )
    require(
        reference["subjects"] == 32
        and reference["cdt"] == 3
        and reference["mask_voxels"] == 512
        and candidate["peak_allocated"] > 0
        and "H200" in candidate["device"],
        "invalid protocol",
    )
    src = original / "original/glm_results000"
    dst = run / "candidate/group"
    meta = read(one(dst, "**/*statmap.json"))
    require(
        meta["CDT"] == 3
        and len(meta["Participants"]) == 32
        and meta["VoxelCount"] == 512,
        "candidate metadata",
    )
    blocks = [
        np.load(f, allow_pickle=False) for f in sorted(src.glob("stat_map*_iter*.npy"))
    ]
    require(
        [b.shape for b in blocks] == [(512, 200), (512, 200), (512, 112)],
        "invalid native tiles",
    )
    indices = np.triu_indices(512, 1)
    values = np.column_stack(blocks)[indices]
    other = np.load(run / "replay_z.npy", allow_pickle=False)
    require(
        values.shape == other.shape == (130816,)
        and np.isfinite(values).all()
        and np.isfinite(other).all(),
        "invalid upper triangle",
    )
    above = np.abs(values) > 3
    ref_edges = {
        (int(indices[0][i]), int(indices[1][i])): values[i]
        for i in np.flatnonzero(above)
    }
    cand_edges = {}
    endpoints = {}
    cluster_rows = []
    with one(dst, "**/*clusters_stat.tsv").open() as fp:
        for row in csv.DictReader(fp, delimiter="\t"):
            cluster_rows.append(
                [
                    float(row[k])
                    for k in [
                        "edges",
                        "p_fwer",
                        "p_uncorrected",
                        "max_z",
                        "region1_voxels",
                        "region2_voxels",
                    ]
                ]
            )
            key = int(row["cluster"])
            require(key not in endpoints, "duplicate cluster")
            endpoints[key] = float(row["p_fwer"]) < 0.05
    ref_map = nib.load(src / "MA_CDT=3.0.nii.gz")
    actual_map = nib.load(one(dst, "**/*statmap.nii.gz"))
    require(
        ref_map.shape == actual_map.shape
        and np.prod(ref_map.shape) == 512
        and np.allclose(ref_map.affine, actual_map.affine, atol=1e-5, rtol=0),
        "invalid map grid",
    )

    def point(x):
        return int(np.ravel_multi_index(tuple(x), ref_map.shape))

    accepted = set()
    with gzip.open(one(dst, "**/*edges_relmat.tsv.gz"), "rt") as fp:
        for row in csv.DictReader(fp, delimiter="\t"):
            e = tuple(
                point([int(row[f"voxel{side}_{axis}"]) for axis in "ijk"])
                for side in (1, 2)
            )
            require(e[0] < e[1] and e not in cand_edges, "invalid edge key")
            cand_edges[e] = float(row["z"])
            if endpoints[int(row["cluster"])]:
                accepted.add(e)
    with np.load(src / "BWAS_result_CDT=3.0.npz", allow_pickle=False) as npz:
        table = npz["result_table"]
        significant = {(point(r[:3]), point(r[3:6])) for r in npz["FC_6d_mat_cl"]}
    mat = loadmat(src / "BWAS_result_CDT=3.0.mat", variable_names=["result_table"])
    require(np.array_equal(mat["result_table"], table), "native MAT and NPZ disagree")
    cand_table = np.asarray(cluster_rows)
    require(
        table.shape == cand_table.shape and np.isfinite(cand_table).all(),
        "cluster tables differ in size",
    )
    # Equal-size clusters may be written in different orders.
    cost = (table[:, None, [0, 4, 5]] != cand_table[None, :, [0, 4, 5]]).any(
        -1
    ) * 1.0e6 + np.abs(table[:, None, 3] - cand_table[None, :, 3])
    i, j = linear_sum_assignment(cost)
    diff = np.abs(table[i] - cand_table[j])
    ma = np.abs(ref_map.get_fdata() - actual_map.get_fdata())
    require(np.isfinite(ma).all(), "nonfinite MA")
    replay_edges = {
        (int(indices[0][k]), int(indices[1][k])): other[k]
        for k in np.flatnonzero(abs(other) > 3.0)
    }
    require(
        cand_edges.keys() == replay_edges.keys()
        and max(abs(cand_edges[k] - replay_edges[k]) for k in cand_edges) < 1.0e-6,
        "timed output and replay disagree",
    )
    delta = np.abs(other - values)
    detail = dict(
        all_edges=values.size,
        all_z_mae=float(delta.mean()),
        all_z_max=float(delta.max()),
        reference_above=len(ref_edges),
        candidate_above=len(cand_edges),
        calls_disagree=len(ref_edges.keys() ^ cand_edges.keys()),
        common_z_mae=float(
            np.mean(
                [
                    abs(ref_edges[k] - cand_edges[k])
                    for k in ref_edges.keys() & cand_edges.keys()
                ]
            )
        ),
        n_clusters=len(table),
        cluster_size_or_region_count_mismatches=int(
            np.any(diff[:, [0, 4, 5]] != 0, axis=1).sum()
        ),
        p_fwer_max_abs=float(diff[:, 1].max()),
        p_uncorrected_max_abs=float(diff[:, 2].max()),
        max_signed_z_max_abs=float(diff[:, 3].max()),
        reference_significant=int((table[:, 1] < 0.05).sum()),
        candidate_significant=sum(endpoints.values()),
        significant_edge_mismatches=len(accepted ^ significant),
        significant_edge_count=len(significant),
        ma_voxels=int(ma.size),
        ma_voxels_changed=int((ma != 0).sum()),
        ma_reference_nonzero=int(np.count_nonzero(ref_map.get_fdata())),
    )
    return dict(
        source="ABIDE II KKI",
        scope="one group, 512-voxel real crop; full statistical API vs upstream through MAT",
        reference=reference,
        fnit=candidate,
        stats_ratio=reference["statistics_s"] / candidate["api_s"],
        accuracy=detail,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["original", "candidate", "out"]:
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    result = compare(a.original, a.candidate)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["stats_ratio"], result["accuracy"])
