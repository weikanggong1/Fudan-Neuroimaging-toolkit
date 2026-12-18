"""三维 TOF 配对验证。只读参考和待测文件，独立输出数值及叠加图。

示例
  python compare_mra.py --tof angio.nii.gz --anat anat --flirt flirt --cpu cpu \
      --mra work/mra --out comparison --cpu-brain brain.nii.gz

只评估配准与血管增强实现的一致性。CPU 掩膜并非人工血管标注。
"""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def load(path, like=None, mask=False):
    image = nib.load(path)
    if len(image.shape) != 3:
        raise ValueError(f"Expected 3D image in {path.name}")
    if like is not None and (like.shape != image.shape or
                             not np.allclose(like.affine, image.affine, atol=1e-4, rtol=0)):
        raise ValueError(f"Unexpected voxel grid in {path.name}")
    data = np.asarray(image.dataobj, dtype=None if mask else np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite values in {path.name}")
    if mask and np.any((data != 0) & (data != 1)):
        raise ValueError(f"Expected a binary mask in {path.name}")
    return image, data.astype(bool, copy=False) if mask else data


def summary(values):
    if values.size == 0:
        return {"n": 0}
    p50, p95 = np.percentile(values, [50, 95])
    return dict(n=int(values.size), mean=float(values.mean()), median=float(p50),
                p95=float(p95), max=float(values.max()))


def continuous(reference, tested, select):
    x = reference[select].astype(np.float64)
    y = tested[select].astype(np.float64)
    if x.size == 0:
        return {"n": 0, "r": None}
    d = y - x
    ae = np.abs(d)
    correlation = float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None
    return dict(n=int(x.size), r=correlation, mae=float(ae.mean()),
                rmse=float(np.sqrt(np.mean(d*d))), bias=float(d.mean()),
                abs_p95=float(np.percentile(ae, 95)), abs_max=float(ae.max()),
                reference_mean=float(x.mean()), fnit_mean=float(y.mean()))


def binary(reference, tested, voxel_mm3):
    n1 = int(np.count_nonzero(reference))
    n2 = int(np.count_nonzero(tested))
    both = int(np.count_nonzero(reference & tested))
    union = n1 + n2 - both
    return dict(reference_voxels=n1, fnit_voxels=n2, overlap_voxels=both,
                reference_only_voxels=n1-both, fnit_only_voxels=n2-both,
                reference_mm3=n1*voxel_mm3, fnit_mm3=n2*voxel_mm3,
                fnit_minus_reference_mm3=(n2-n1)*voxel_mm3,
                dice=(2*both / (n1+n2) if n1+n2 else None),
                jaccard=(both / union if union else None))


def scaled_mm(image):
    matrix = np.diag([*image.header.get_zooms()[:3], 1.])
    if np.linalg.det(image.affine[:3, :3]) > 0:
        matrix[0, 0] *= -1
        matrix[0, 3] = -(image.shape[0]-1)*matrix[0, 0]
    return matrix


def fov(shape, source_shape, pull_voxel):
    """T1 体素中心在源图内，严格使用 [0, n-1]。"""
    grids = np.ogrid[tuple(slice(n) for n in shape)]
    valid = np.ones(shape, dtype=bool)
    for row, n in zip(pull_voxel[:3], source_shape):
        coordinate = row[3] + sum(w*x for w, x in zip(row[:3], grids))
        valid &= (coordinate >= 0) & (coordinate <= n-1)
    return valid


def check_matrix(matrix):
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("Expected a finite 4 x 4 homogeneous transform")
    rotation = matrix[:3, :3]
    if abs(np.linalg.det(rotation)-1) > 0.002 or not np.allclose(rotation.T@rotation, np.eye(3), atol=.002):
        raise ValueError("Expected a proper rigid transform")


def registration(args, source, target, t1brain):
    _, reference = load(args.flirt / "TOF_to_T1.nii.gz", target)
    _, tested = load(args.mra / "space-T1w_angio.nii.gz", target)
    _, saved_fov = load(args.mra / "space-T1w_desc-coverage_mask.nii.gz", target, mask=True)
    ras_file = args.flirt / "TOF_to_T1_RAS.mat"
    mat_file = args.flirt / "TOF_to_T1.mat"
    if mat_file.is_file():
        matrix = np.loadtxt(mat_file)
        ref_ras = (target.affine @ np.linalg.inv(scaled_mm(target)) @ matrix @
                   scaled_mm(source) @ np.linalg.inv(source.affine))
        if ras_file.is_file() and not np.allclose(ref_ras, np.loadtxt(ras_file), rtol=0, atol=1e-4):
            raise ValueError("FSL and RAS transforms disagree")
    else:
        ref_ras = np.loadtxt(ras_file)
    test_ras = np.loadtxt(args.mra / "tof_to_T1_ras.txt")
    inverse, fields = [], []
    for forward in (ref_ras, test_ras):
        check_matrix(forward)
        inverse.append(np.linalg.inv(forward) @ target.affine)
        fields.append(fov(target.shape, source.shape, np.linalg.inv(source.affine) @ inverse[-1]))
    shared = fields[0] & fields[1] & t1brain
    if not shared.any():
        raise ValueError("No shared acquired brain support")
    vox = np.stack(np.nonzero(shared))
    delta = inverse[1] - inverse[0]
    epe = np.linalg.norm(delta[:3, :3] @ vox + delta[:3, 3:4], axis=0)
    # 极分解排除矩阵文本保存及近刚体数值误差对夹角的影响。
    u, _, vh = np.linalg.svd((test_ras @ np.linalg.inv(ref_ras))[:3, :3])
    angle = np.degrees(np.arccos(np.clip((np.trace(u @ vh)-1)/2, -1, 1)))
    mm3 = float(abs(np.linalg.det(target.affine[:3, :3])))
    note = dict(support="T1 brain intersect both strict source-center fields of view",
                baseline="FLIRT", brain_voxels=int(t1brain.sum()), common_voxels=int(shared.sum()),
                fov_whole=binary(*fields, mm3),
                fov_in_brain=binary(fields[0] & t1brain, fields[1] & t1brain, mm3),
                fnit_fov_vs_geometry_disagreements=int(np.count_nonzero(fields[1] ^ saved_fov)),
                relative_rotation_deg=float(angle), pull_error_mm=summary(epe),
                registered_intensity=continuous(reference, tested, shared))
    saved_ref = args.flirt / "TOF_to_T1_fov.nii.gz"
    if saved_ref.exists():
        _, ref_fov = load(saved_ref, target, mask=True)
        note["reference_fov_vs_geometry_disagreements"] = int(np.count_nonzero(fields[0] ^ ref_fov))
    return note, (reference, tested, shared)


def lower_median(x):
    k = (x.size-1)//2
    return np.partition(x, k)[k]


def segmentation(args, source, raw, cpu):
    _, brain = load(args.mra / "desc-brain_mask.nii.gz", source, mask=True)
    brain_hash = cpu.get("sha256", {}).get("brain")
    if args.cpu_brain is not None:
        if brain_hash and sha256(args.cpu_brain) != brain_hash:
            raise ValueError("Specified CPU brain file disagrees with cpu.json")
        _, cpu_brain = load(args.cpu_brain, source, mask=True)
        input_check = "voxel comparison"
    elif brain_hash and brain_hash == sha256(args.mra / "desc-brain_mask.nii.gz"):
        cpu_brain = brain
        input_check = "same SHA-256"
    else:
        raise ValueError("Supply --cpu-brain with the actual CPU input to verify matching brain support")
    ref_score = load(args.cpu / "score.nii.gz", source)[1]
    test_score = load(args.mra / "desc-vesselness_map.nii.gz", source)[1]
    ref_mask = load(args.cpu / "mask.nii.gz", source, mask=True)[1]
    test_mask = load(args.mra / "desc-vessels_mask.nii.gz", source, mask=True)[1]
    foreground = cpu_brain & (raw > 0)
    values = raw[foreground]
    if values.size == 0:
        raise ValueError("Empty positive foreground")
    median = lower_median(values)
    mad = lower_median(np.abs(values - median))
    if mad <= 0:
        raise ValueError("Degenerate foreground")
    std = np.float32(1.4826) * mad
    candidate = foreground & (((raw - median) / std) >= 3)
    del values, foreground
    candidate[[0, -1], :, :] = False
    candidate[:, [0, -1], :] = False
    candidate[:, :, [0, -1]] = False
    if "candidate_voxels" in cpu and int(candidate.sum()) != cpu["candidate_voxels"]:
        raise ValueError("Reconstructed candidate count differs from CPU reference")
    nonzero = (ref_score != 0) | (test_score != 0)
    mm3 = float(np.prod(np.asarray(source.header.get_zooms()[:3], dtype=np.float64)))
    note = dict(baseline="NumPy/SciPy CPU", brain_check=input_check,
                same_brain=bool(np.array_equal(brain, cpu_brain)),
                brain=binary(cpu_brain, brain, mm3),
                median=float(median), mad=float(mad), robust_std=float(std),
                score_cpu_candidates=continuous(ref_score, test_score, candidate),
                score_nonzero_union=continuous(ref_score, test_score, nonzero),
                reference_nonzero_outside_candidates=int(np.count_nonzero((ref_score != 0) & ~candidate)),
                fnit_nonzero_outside_candidates=int(np.count_nonzero((test_score != 0) & ~candidate)),
                mask_whole_grid=binary(ref_mask, test_mask, mm3))
    return note, (cpu_brain, ref_mask, test_mask)


def orient(array, obj):
    axes = nib.orientations.io_orientation(obj.affine)
    return nib.orientations.apply_orientation(array, axes)


def plot(path, target, t1, registered, source, raw, segmented, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reference, tested, overlap = [orient(x, target) for x in registered]
    structural = orient(t1, target)
    brain, ref_mask, test_mask = [orient(x, source) for x in segmented]
    signal = orient(raw, source)
    fig, axes = plt.subplots(3, 4, figsize=(14.8, 12.8), facecolor="#0d1521")
    clipping = np.percentile(reference[overlap], 99.95)
    t1max = np.percentile(structural[overlap], 99.8)
    error = np.abs(tested[overlap] - reference[overlap])
    errmax = max(float(np.percentile(error, 99.9)), float(error.max()) * .01, .0001)
    rows = np.flatnonzero(overlap.sum((0, 1)) > .35 * overlap.sum((0, 1)).max())
    indices = np.rint(np.quantile(rows, [.32, .63])).astype(int)

    def style(ax, label):
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, color="#dbeafb", fontsize=11, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)

    for row, z in enumerate(indices):
        valid = overlap[:, :, z]
        f = reference[:, :, z]
        g = tested[:, :, z]
        titles = (f"T1   |   axial {z}", "FLIRT", "FNIT", "Absolute intensity difference")
        for col, (data, maximum) in enumerate(((structural[:, :, z], t1max), (f, clipping),
                                               (g, clipping), (np.abs(g-f), errmax))):
            ax = axes[row, col]
            style(ax, titles[col])
            display = np.where(valid, data, 0).T
            ax.imshow(display, vmin=0, vmax=maximum, cmap="inferno" if col==3 else "gray",
                      origin="lower", interpolation="nearest")
    # 二值重叠先逐体素计算再做投影，避免两条不同深度的血管误算成同一处。
    max_signal = np.percentile(signal[brain], 99.98)
    mip = np.where(brain, signal, 0).max(axis=2).T
    both = (ref_mask & test_mask).any(axis=2).T
    cpu_only = (ref_mask & ~test_mask).any(axis=2).T
    gpu_only = (test_mask & ~ref_mask).any(axis=2).T
    legend = ("TOF   |   brain MIP", "CPU   |   mask MIP", "FNIT   |   mask MIP", "Voxel overlap   |   MIP")
    for col, data in enumerate((mip, ref_mask.any(axis=2).T, test_mask.any(axis=2).T)):
        ax = axes[2, col]
        style(ax, legend[col])
        ax.imshow(data, cmap="gray", origin="lower", vmin=0, vmax=max_signal if col==0 else 1,
                  interpolation="nearest")
    rgb = np.zeros((*both.shape, 3), dtype=np.float32)
    rgb[both] = [.8, .84, .88]
    rgb[cpu_only] = [1., .53, .18]
    rgb[gpu_only] = [.08, .82, 1.]
    rgb[cpu_only & gpu_only] = [1., .3, .83]
    style(axes[2, 3], legend[3])
    axes[2, 3].imshow(rgb, origin="lower", interpolation="nearest")
    fig.subplots_adjust(left=.037, right=.98, bottom=.084, top=.9, wspace=.045, hspace=.16)
    reg = report["registration"]
    seg = report["segmentation"]
    corr = reg["registered_intensity"]["r"]
    dice = seg["mask_whole_grid"]["dice"]
    fmt = lambda x: "n/a" if x is None else f"{x:.6f}"
    fig.text(.04, .963, "TOF angiography   |   Paired numerical validation", fontsize=18,
             weight="bold", color="white")
    fig.text(.04, .939, f"Shared T1 coverage   r = {fmt(corr)}     Mean pull difference = "
             f"{reg['pull_error_mm']['mean']:.4f} mm     Whole-grid mask Dice = {fmt(dice)}"
             "     Axial RAS, left on left", fontsize=11, color="#b6d5f2")
    fig.text(.04, .918, f"TOF intensity window 0 to {clipping:.2f}     Absolute difference 0 to "
             f"{errmax:.2f}     Both registration panels use the same brain and field-of-view intersection.",
             color="#a9bfdb", fontsize=10)
    fig.text(.04, .051, "Gray   shared voxels        Orange   CPU only        Cyan   FNIT only        "
             "Pink   both kinds of disagreement along the same projection ray", color="#cee4fa", fontsize=10)
    caution = "Shared brain mask." if seg["same_brain"] else "Different brain masks. Comparison includes this input difference."
    fig.text(.04, .029, caution + "  CPU agreement does not measure accuracy against manual labels.",
             color="#fbcfa5", fontsize=10)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt, helptext in (("tof", "三维 TOF 图像或只含一个 *angio.nii.gz 的 anat 目录"),
                          ("anat", "T1.nii.gz 与 T1_mask.nii.gz 所在目录"),
                          ("flirt", "FSL 参考目录，含 TOF_to_T1.nii.gz 和配准矩阵"),
                          ("cpu", "CPU 参考目录，含 score.nii.gz、mask.nii.gz 和 cpu.json"),
                          ("mra", "FNIT 工作目录下的 mra 子目录"),
                          ("out", "验证输出目录")):
        p.add_argument("--"+opt, type=Path, required=True, help=helptext)
    p.add_argument("--cpu-brain", type=Path, help="CPU 用的脑掩膜。两端压缩文件 SHA 不同时需提供")
    args = p.parse_args()
    if args.tof.is_dir():
        files = list(args.tof.glob("*angio.nii.gz"))
        if len(files) != 1:
            raise ValueError("Specify exactly one original TOF NIfTI with --tof")
        args.tof = files[0]
    args.out.mkdir(exist_ok=True, parents=True)
    cpu = read_json(args.cpu / "cpu.json")
    fsl = read_json(args.flirt / "reference.json")
    checks = ((args.tof, cpu.get("sha256", {}).get("tof")),
              (args.tof, fsl.get("source", {}).get("sha256")),
              (args.anat / "T1.nii.gz", fsl.get("target", {}).get("sha256")),
              (args.flirt / "TOF_to_T1.nii.gz", fsl.get("result", {}).get("sha256")),
              (args.flirt / "TOF_to_T1.mat", fsl.get("matrix_sha256")),
              (args.cpu / "score.nii.gz", cpu.get("sha256", {}).get("score")),
              (args.cpu / "mask.nii.gz", cpu.get("sha256", {}).get("mask")))
    checked = 0
    for file, expected in checks:
        if expected is not None:
            if sha256(file) != expected:
                raise ValueError(f"Reference checksum mismatch for {file.name}")
            checked += 1
    source, raw = load(args.tof)
    target, t1 = load(args.anat / "T1.nii.gz")
    _, t1brain = load(args.anat / "T1_mask.nii.gz", target, mask=True)
    reg, registered = registration(args, source, target, t1brain)
    seg, segmented = segmentation(args, source, raw, cpu)
    report = dict(registration=reg, segmentation=seg,
                  notes="Numerical agreement only. Bias = FNIT minus reference. No manual vessel labels.",
                  verified_reference_hashes=checked,
                  reference_seconds=dict(flirt_command=fsl.get("seconds"), cpu_read_compute_write=cpu.get("total_seconds"),
                                         cpu_compute=cpu.get("compute_seconds"), cpu_filters=cpu.get("filters_seconds")))
    plot(args.out / "comparison.png", target, t1, registered, source, raw, segmented, report)
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
