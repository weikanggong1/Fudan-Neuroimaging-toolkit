"""独立 CPU 基准，仅检验 3D 亮血管增强和阈值连通分割的数值一致性。

输入为同一网格的原始三维 TOF 和二值脑掩膜。掩膜由两端共享。
输出 score.nii.gz、mask.nii.gz 和 cpu.json。运行时仅需 nibabel、NumPy 和 SciPy。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

# 固定 CPU 线程数，必须在导入数组库之前设置。
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import nibabel as nib
import numpy as np
import scipy
from scipy import ndimage


SCALES_MM = (0.35, 0.60, 1.0, 1.6)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def median_lower(values):
    index = (values.size - 1) // 2
    return np.partition(values, index)[index]


def response(smoothed, candidates, spacing, sigma_mm):
    """在候选位置计算三轴中心差分和全部三个混合偏导，按物理尺度归一化。"""
    volume = np.ascontiguousarray(smoothed)
    strides = [int(value // volume.itemsize) for value in volume.strides]
    flat = volume.ravel()
    hessian = np.empty((candidates.size, 3, 3), np.float32)
    center = flat[candidates]
    for i, di in enumerate(strides):
        second = flat[candidates + di] - 2 * center + flat[candidates - di]
        hessian[:, i, i] = second / np.float32(spacing[i] ** 2)
        for j in range(i):
            dj = strides[j]
            mixed = (flat[candidates + di + dj] - flat[candidates + di - dj]
                     - flat[candidates - di + dj] + flat[candidates - di - dj])
            mixed /= np.float32(4 * spacing[i] * spacing[j])
            hessian[:, j, i] = hessian[:, i, j] = mixed
    hessian *= np.float32(sigma_mm ** 2)
    eigen = np.linalg.eigvalsh(hessian)
    order = np.argsort(np.abs(eigen), axis=1, kind="stable")
    l1, l2, l3 = np.take_along_axis(eigen, order, axis=1).T
    bright = (l2 < 0) & (l3 < 0)
    a, b, c = l1[bright], l2[bright], l3[bright]
    ra = np.abs(b / c)
    rb = np.abs(a) / np.sqrt(np.abs(b * c))
    norm_squared = a*a + b*b + c*c
    result = np.zeros_like(l1)
    result[bright] = ((1 - np.exp(-(ra * ra) / .5)) * np.exp(-(rb * rb) / .5)
                      * (1 - np.exp(-norm_squared / 8)))
    return result


def segment(raw, brain, spacing):
    """返回 float32 多尺度最大响应、uint8 分割以及统计。spacing 沿三个数组轴，单位毫米。"""
    start = perf_counter()
    raw = np.asarray(raw, dtype=np.float32)
    spacing = np.asarray(spacing, dtype=np.float64)
    if raw.ndim != 3 or brain.shape != raw.shape or min(raw.shape) < 3:
        raise ValueError("Expected matching 3D arrays with at least three voxels per axis")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or not np.all(spacing > 0):
        raise ValueError("Invalid voxel spacing")
    foreground = (brain > 0) & (raw > 0) & np.isfinite(raw)
    values = raw[foreground]
    if not values.size:
        raise ValueError("No positive finite foreground")
    median = median_lower(values)
    mad = median_lower(np.abs(values - median))
    if not mad > 0:
        raise ValueError("Zero median absolute deviation")
    scale = np.float32(1.4826) * mad
    z = np.ascontiguousarray(raw, dtype=np.float32).copy()
    z -= median
    z /= scale
    z[~np.isfinite(raw)] = 0
    np.clip(z, -6, 40, out=z)
    candidate = foreground & (z >= 3)
    for axis in range(3):
        for edge in (0, -1):
            face = [slice(None)] * 3
            face[axis] = edge
            candidate[tuple(face)] = False
    indices = np.flatnonzero(candidate)
    info = dict(foreground_voxels=int(values.size), median=float(median), mad=float(mad),
                robust_std=float(scale), candidate_voxels=int(indices.size),
                raw_nonfinite_voxels=int((~np.isfinite(raw)).sum()),
                normalize_candidates_seconds=perf_counter() - start)
    del values, foreground
    print("Foreground", info, flush=True)
    scores = np.zeros(indices.size, np.float32)
    scales = []
    for sigma in SCALES_MM:
        tick = perf_counter()
        smoothed = ndimage.gaussian_filter(z, sigma=sigma / spacing, output=np.float32,
                                           mode="nearest", truncate=3.5)
        filtered = perf_counter()
        across = response(smoothed, indices, spacing, sigma)
        np.maximum(scores, across, out=scores)
        del smoothed, across
        end = perf_counter()
        scales.append(dict(sigma_mm=sigma, sigma_vox=(sigma / spacing).tolist(),
                           gaussian_seconds=filtered - tick, hessian_frangi_seconds=end - filtered,
                           seconds=end - tick))
        print("Scale", scales[-1], flush=True)
    tick = perf_counter()
    score = np.zeros(z.shape, np.float32)
    score.ravel()[indices] = scores
    del scores, indices
    high = candidate & (z >= 6) & (score >= .10)
    low = candidate & ((score >= .025) | (z >= 10))
    labels, count = ndimage.label(low, structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    seeded = np.zeros(count + 1, bool)
    seeded[labels[high]] = True
    seeded[0] = False
    mm3 = float(np.prod(spacing))
    keep = seeded & (sizes * mm3 >= 1.)
    mask = keep[labels].astype(np.uint8)
    done = perf_counter()
    voxels = int(mask.sum())
    info.update(scales=scales, voxel_mm3=mm3, min_voxels=int(np.ceil(1. / mm3)),
                high_voxels=int(high.sum()), low_voxels=int(low.sum()), components=int(count),
                seeded_components=int(seeded.sum()), retained_components=int(keep.sum()),
                mask_voxels=voxels, mask_mm3=voxels * mm3, score_max=float(score.max()),
                score_nonzero=int(np.count_nonzero(score)), label_mask_seconds=done - tick,
                filters_seconds=sum(s["seconds"] for s in scales), algorithm_seconds=done - start)
    return score, mask, info


def save_like(reference, array, path):
    header = reference.header.copy()
    header.set_data_dtype(array.dtype)
    header["cal_min"] = 0
    header["cal_max"] = 1
    image = nib.Nifti1Image(array, reference.affine, header)
    nib.save(image, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tof", required=True, type=Path, help="原始三维 TOF NIfTI")
    parser.add_argument("--brain", required=True, type=Path, help="同网格脑掩膜 NIfTI")
    parser.add_argument("--out", required=True, type=Path, help="独立输出目录")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    scorefile, maskfile, reportfile = (args.out / name for name in
                                       ("score.nii.gz", "mask.nii.gz", "cpu.json"))
    if any(path.exists() for path in (scorefile, maskfile, reportfile)):
        raise FileExistsError("Choose a fresh output directory")
    start = perf_counter()
    image = nib.load(args.tof)
    brain = nib.load(args.brain)
    if image.shape != brain.shape or not np.allclose(image.affine, brain.affine, rtol=0, atol=1.e-4):
        raise ValueError("Grid mismatch")
    spacing = np.asarray(image.header.get_zooms()[:3], np.float64)
    data = np.asarray(image.dataobj, np.float32)
    region = np.asarray(brain.dataobj)
    ready = perf_counter()
    score, mask, report = segment(data, region, spacing)
    computed = perf_counter()
    save_like(image, score, scorefile)
    save_like(image, mask, maskfile)
    saved = perf_counter()
    for file, original in ((scorefile, score), (maskfile, mask)):
        result = nib.load(file)
        if not np.allclose(image.affine, result.affine, rtol=0, atol=1.e-4):
            raise RuntimeError("Output affine differs")
        if not np.array_equal(original, np.asarray(result.dataobj)):
            raise RuntimeError("Output data differ after round trip")
    report.update(shape=list(image.shape), spacing_mm=spacing.tolist(),
                  versions=dict(nibabel=nib.__version__, numpy=np.__version__, scipy=scipy.__version__),
                  threads=1, read_seconds=ready - start, compute_seconds=computed - ready,
                  write_seconds=saved - computed, total_seconds=saved - start,
                  timing_scope="NIfTI read, CPU processing and NIfTI write. Excludes imports, checksums and post-write checks.",
                  sha256=dict(tof=checksum(args.tof), brain=checksum(args.brain),
                              score=checksum(scorefile), mask=checksum(maskfile),
                              script=checksum(Path(__file__))))
    reportfile.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Done", report["total_seconds"], report["mask_voxels"], flush=True)


if __name__ == "__main__":
    main()
