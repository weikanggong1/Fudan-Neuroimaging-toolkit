"""FNIT ico7 重建后的软脑膜、曲率和灰白质对比度统计。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import torch

from .curvature_stats_python import MAP_ORDER, _format_section
from .curvature_stats_torch import curvature_summary_tensor
from .mesh_folding_gpu import _Normals
from .mesh_metrics_gpu import _areas, _stats
from .surface_roi_curvature_gpu import _principal_curvatures_tensor

_HEMIS = ("lh", "rh")
_EXCLUDED = {"unknown", "corpuscallosum", "medial_wall"}


def _tensor(x, device, integer=False):
    # nibabel 的 MGH/MGZ 可为大端格式。只在 I/O 边界转换为本机字节序。
    return torch.as_tensor(np.asarray(x, dtype=np.int64 if integer else np.float32), device=device)


def _affine(moving, orig, device):
    """仿照 vol2surf_contrast_python 的 FP32 余子式与逐项乘加，在设备上配准。"""
    def native(img):
        mat = torch.eye(4, device=device, dtype=torch.float32)
        mat[:3, :3] = _tensor(img.header["Mdc"], device).T * _tensor(img.header["delta"], device)
        center = torch.tensor(img.shape, dtype=torch.float64, device=device) / 2
        offset = (mat[:3, :3].double() * center).sum(1).float()
        mat[:3, 3] = _tensor(img.header["Pxyz_c"], device) - offset
        return mat

    def det3(mat):
        a, b, c = mat.unbind(-2)
        return (a[..., 0]*b[..., 1]*c[..., 2] - a[..., 0]*c[..., 1]*b[..., 2]
                - b[..., 0]*a[..., 1]*c[..., 2] + b[..., 0]*c[..., 1]*a[..., 2]
                + c[..., 0]*a[..., 1]*b[..., 2] - c[..., 0]*b[..., 1]*a[..., 2])

    def inv(mat):
        axes = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], device=device)
        sign = mat.new_tensor([1., -1., 1., -1.])
        minors = mat[axes[:, None, :, None], axes[None, :, None, :]]
        return det3(minors).T * (sign[:, None] * sign) * det3(mat[:3, :3]).reciprocal()

    def multiply(a, b):
        return sum(a[:, i:i+1]*b[i] for i in range(4))

    src = _tensor(moving.header.get_vox2ras_tkr(), device)
    dst = _tensor(orig.header.get_vox2ras_tkr(), device)
    reg = multiply(multiply(multiply(src, inv(native(moving))), native(orig)), inv(dst))
    matrix = multiply(inv(src), reg)
    if not torch.isfinite(matrix).all():
        raise ValueError("Invalid MRI affine")
    return matrix


def _sample(source, points, affine):
    """复用 pctsurfcon 的最近体素越界判定与双精度三线性插值顺序。"""
    coord = (sum(points[:, i:i+1] * affine[:3, i] for i in range(3)) + affine[:3, 3]).double()
    size = torch.tensor(source.shape, device=source.device)
    nearest = torch.floor(coord + .5).long()
    inside = ((nearest >= 0) & (nearest < size)).all(1)
    coord = torch.minimum(coord.clamp_min(0), (size - 1).double())
    lo = coord.floor().long()
    hi = torch.minimum(lo + 1, size - 1)
    frac = coord - lo
    values = torch.zeros(len(coord), device=source.device, dtype=torch.float64)
    for i in range(8):
        bits = (i//4, i//2 % 2, i % 2)
        idx = tuple((hi if bit else lo)[:, k] for k, bit in enumerate(bits))
        a, b, c = [(frac[:, k] if bit else 1-frac[:, k]) for k, bit in enumerate(bits)]
        values += (a*b*c)*source[idx]
    return values.float().masked_fill(~inside, 0), inside


def _topology(faces, n):
    """GPU 上的原序入射面与有向边，支持 ico7 和任意度数的闭合参考网格。"""
    device = faces.device
    centers = torch.arange(n, device=device)
    flat = faces.flatten()
    row, perm = flat.sort(stable=True)
    offsets = torch.searchsorted(row, centers)
    degree = torch.diff(offsets, append=offsets.new_full((1,), len(row)))
    width = int(degree.max())
    if int(degree.min()) < 3 or width > 64:
        raise ValueError("unsupported vertex degree")
    slots = torch.arange(width, device=device)[None, :]
    valid = slots < degree[:, None]
    entries = perm[offsets[:, None] + torch.where(valid, slots, 0)]
    ids, corners = entries // 3, entries % 3
    prev, nxt = faces[ids, (corners+2) % 3], faces[ids, (corners+1) % 3]
    forward = nxt.masked_fill(~valid, n).sort(1).values
    backward = prev.masked_fill(~valid, n).sort(1).values
    if (not torch.equal(forward, backward) or (forward == centers[:, None]).any()
            or ((forward[:, 1:] == forward[:, :-1]) & valid[:, 1:]).any()):
        raise ValueError("boundary, inconsistent winding or duplicate edge")
    return _Normals(prev, nxt, valid), ids, valid, forward.masked_fill(~valid, 0)


def _pial_stats(white, pial, faces, groups, names, cortex, thick, parea, normals, adj, valid, hemi, subject):
    """用已有 no-th3 与两跳 SVD 公式，软脑膜三角形决定 SurfArea。"""
    size = len(white)
    principal = []
    normal = normals.evaluate_tensor(pial)
    # 对每个顶点取一跳与二跳邻点并集。小块限制可变度参考网格的显存。
    for start in range(0, size, 8192):
        section = slice(start, min(start+8192, size))
        direct, mask = adj[section], valid[section]
        other = adj[direct].masked_fill(~(mask[:, :, None] & valid[direct]), size)
        joined = torch.cat((direct.masked_fill(~mask, size), other.flatten(1)), 1).sort(1).values
        unique = joined != torch.arange(start, section.stop, device=white.device)[:, None]
        unique[:, 1:] &= joined[:, 1:] != joined[:, :-1]
        packed = joined.masked_fill(~unique, size).sort(1).values
        # 求解器要求目标点与邻点共享顶点域。先按行压紧，随后一次性调用。
        principal.append(packed[:, :int((packed < size).sum(1).max())].contiguous())
    width = max(table.shape[1] for table in principal)
    neighbors = torch.cat([torch.nn.functional.pad(t, (0, width-t.shape[1]), value=size) for t in principal])
    active = neighbors < size
    k = _principal_curvatures_tensor(pial, normal, neighbors.masked_fill(~active, 0), active)
    wt, _ = _areas(white, faces)
    pt, _ = _areas(pial, faces)
    # _stats 以第一个三角面积数组计算区域面积，以两面的平均值计算体积。
    data = _stats(groups, names, faces, thick, parea*cortex, pt, wt, k)
    count = torch.zeros(len(names), device=white.device, dtype=torch.long).index_add_(0, groups, cortex.long())
    data[:, 5:7] *= (data[:, 0]/count.clamp_min(1))[:, None]
    included = torch.tensor([name.lower() not in _EXCLUDED for name in names], device=white.device)
    use = cortex & included[groups]
    if (not torch.isfinite(data).all() or not use.any()
            or ((count == 0) & (data[:, 0] != 0) & included).any()):
        raise ValueError("invalid pial region statistics or cortex selection")
    rows = []
    for name, vals in zip(names, data.tolist()):
        n, area, vol, mean, std, cm, cg, fold, intrinsic = vals
        if name.lower() not in _EXCLUDED and n > 0:
            rows.append(f"{name:<40}  {int(n):5d}  {area:5.0f}  {vol:5.0f}  "
                        f"{mean:5.3f} {std:5.3f}  {cm:8.3f}  {cg:8.3f}  {fold:7.0f}  {intrinsic:6.1f}")
    lines = ["# FNIT CUDA cortical parcellation statistics, pial, no-th3",
             f"# subjectname {subject}", f"# hemi {hemi}", f"# AnnotationFile label/{hemi}.aparc.annot",
             f"# Measure Cortex, NumVert, Number of Vertices, {int(use.sum())}, unitless",
             f"# Measure Cortex, PialSurfArea, Pial Surface Total Area, {float(parea[use].double().sum()):g}, mm^2",
             f"# Measure Cortex, MeanThickness, Mean Thickness, {float(thick[use].double().mean()):g}, mm",
             "# NTableCols 10", "# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd "
             "MeanCurv GausCurv FoldInd CurvInd", *rows]
    return "\n".join(lines)+"\n", len(rows)


def _contrast(white, normals, thickness, source, matrix, cortex):
    wm, w_ok = _sample(source, white-normals, matrix)
    gm, g_ok = _sample(source, white+(.3*thickness)[:, None]*normals, matrix)
    w, g = wm.double(), gm.double()
    use = cortex & ((w+g) != 0)
    value = ((w-g)/torch.where(use, (w+g)*.5, 1)).float()
    pct = (value.double()*100).float().masked_fill(~use, 0.)
    if not torch.isfinite(pct).all():
        raise ValueError("nonfinite contrast")
    return pct, {"outside_cortex_samples": int((cortex & ~(w_ok & g_ok)).sum()),
                 "zero_sum_in_cortex": int((cortex & ~use).sum())}


def _contrast_stats(groups, names, area, values, hemi, subject):
    """与 mri_segstats --annot --snr 相同的样本标准差、分区名称和列顺序。"""
    v = values.double()
    x = torch.stack((torch.ones_like(v), area.double(), v, v.square()), 1)
    n, a, total, ss = x.new_zeros((len(names), 4)).index_add_(0, groups, x).unbind(1)
    mean = (total / n.clamp_min(1)).float()
    variance = ((n.float()*mean*mean).double() - (2*mean).double()*total + ss) / (n-1).clamp_min(1)
    sd = torch.where(n > 1, variance.clamp_min(0).sqrt().float(), 0)
    low = values.new_full((len(names),), torch.inf).scatter_reduce_(0, groups, values, "amin")
    high = values.new_full((len(names),), -torch.inf).scatter_reduce_(0, groups, values, "amax")
    snr = mean/sd
    fields = torch.stack((n, a, mean, sd, low, high, high-low, snr), 1).tolist()
    rows = []
    base = 1000 if hemi == "lh" else 2000
    for i, (name, line) in enumerate(zip(names, fields)):
        num, area_sum, mu, std, lo, hi, rng, ratio = line
        if num:
            score = "      -nan" if math.isnan(ratio) else f"{ratio:10.4f}"
            rows.append(f"{len(rows)+1:3d} {base+i:4d}  {int(num):8d} {area_sum:10.1f}  {name:<30s} "
                        f"{mu:10.4f} {std:10.4f} {lo:10.4f} {hi:10.4f} {rng:10.4f} {score}")
    columns = "Index SegId NVertices Area_mm2 StructName Mean StdDev Min Max Range SNR"
    lines = ["# Title Segmentation Statistics", "# generating_program fnit", "# anatomy_type surface",
             f"# subjectname {subject}", f"# Annot {subject} {hemi} aparc",
             f"# InVolFile surf/{hemi}.w-g.pct.mgh",
             *[f"# TableCol {i:2d} ColHeader {c}" for i, c in enumerate(columns.split(), 1)],
             f"# NRows {len(rows)}", "# NTableCols 11", "# ColHeaders  "+columns, *rows]
    return "\n".join(lines)+"\n"


def _curv_stats(smooth, faces, ids, valid, adj, textures, hemi):
    """全表面十组纹理的几何、均值、积分与折叠指数。"""
    tri, _ = _areas(smooth, faces)
    parts = tri[ids].masked_fill(~valid, 0.).unbind(1)
    area = (sum(parts[1:], parts[0]).double()/3).float()
    lengths = torch.linalg.vector_norm(smooth[adj]-smooth[:, None, :], dim=2)[valid].double()
    total = tri.double().sum().float()
    geometry = dict(total_area=float(total), average_vertex_area=float(total/len(smooth)),
                    mean_vertex_dist=float(lengths.mean()), std_vertex_dist=float(lengths.std(correction=1)))
    lines, means, indices = [], [], {}
    for key, values in textures.items():
        summary = curvature_summary_tensor(values, area)
        if key in ("FI", "K"):
            idx = (summary["integrals"][:, 0]/(4*math.pi)).float()
            if key == "FI":
                indices["FI"] = float(idx[0])
            else:
                indices.update(ICIp=float(idx[2]), ICIn=float(idx[3]), ICIt=float(idx[0]))
        means.append(summary["mean"])
        row = {k: v.tolist() for k, v in summary.items()}
        raw = key in ("curv", "sulc")
        name = "Raw" if raw else (key.lower() if key in ("K1", "K2") else key)
        lines.append(_format_section(name, key if raw else "smoothwm", hemi, row, geometry, len(area), roi=False))
    means = torch.stack(means)
    lines.append(f"\n{'curv -- calculation type:':<55}{'discrete':>10}\n")
    for label, key in [("Folding Index (FI)", "FI"), ("Intrinsic Curvature Index - positive (ICIp)", "ICIp"),
                       ("Intrinsic Curvature Index - negative (ICIn)", "ICIn"),
                       ("Intrinsic Curvature Index - natural  (ICIt)", "ICIt")]:
        lines.append(f"{'curv -- '+label+':':<55}{indices[key]:10.5f}\n")
    lines.append(f"\nMean across {len(means)} curvatures: {float(means.mean()):8.4e} +- "
                 f"{float(means.std(correction=0)):8.4e}\n\n\n")
    return "".join(lines), indices


def _one(root, hemi, device, raw, volume, matrix):
    started = perf_counter()
    surf = root/"surf"
    stats = root/"stats"
    def read_mesh(name):
        xyz, tri = fs.read_geometry(str(surf/f"{hemi}.{name}"))
        xyz, tri = _tensor(xyz, device), _tensor(tri, device, True)
        if not torch.isfinite(xyz).all() or (tri < 0).any() or (tri >= len(xyz)).any():
            raise ValueError("invalid mesh "+name)
        return xyz, tri

    white, faces = read_mesh("white")
    pial, pf = read_mesh("pial")
    smooth, sf = read_mesh("smoothwm")
    if (white.shape != pial.shape or white.shape != smooth.shape or
            not torch.equal(faces, pf) or not torch.equal(faces, sf)):
        raise ValueError("white, pial, smoothwm must have the same ordered mesh")
    def morph(name):
        x = _tensor(fs.read_morph_data(str(surf/f"{hemi}.{name}")), device)
        if x.shape != (len(white),) or not torch.isfinite(x).all():
            raise ValueError("invalid morph map "+name)
        return x

    thick, area, parea = [morph(k) for k in ("thickness", "area", "area.pial")]
    textures = {"curv": morph("curv"), "sulc": morph("sulc"),
                **{name: morph(f"smoothwm.{name}.crv") for name in MAP_ORDER}}
    annot, _, names = fs.read_annot(str(root/"label"/f"{hemi}.aparc.annot"))
    names = [name.decode() for name in names]
    groups = _tensor(annot, device, True)
    selected = _tensor(fs.read_label(str(root/"label"/f"{hemi}.cortex.label")), device, True)
    if (len(groups) != len(white) or (groups < -1).any() or (groups >= len(names)).any()
            or (selected < 0).any() or (selected >= len(white)).any()
            or names[0].lower() != "unknown" or len(set(names)) != len(names)):
        raise ValueError("inconsistent annotation or cortex label")
    groups = groups.clamp_min(0)
    cortex = torch.zeros_like(groups, dtype=torch.bool)
    cortex[selected] = True
    topology, ids, valid, adj = _topology(faces, len(white))
    torch.cuda.synchronize(device)
    ready = perf_counter()
    ptext, n = _pial_stats(white, pial, faces, groups, names, cortex, thick, parea,
                          topology, adj, valid, hemi, root.name)
    (stats/f"{hemi}.aparc.pial.stats").write_text(ptext)
    after_pial = perf_counter()
    ctext, indices = _curv_stats(smooth, faces, ids, valid, adj, textures, hemi)
    (stats/f"{hemi}.curv.stats").write_text(ctext)
    after_curv = perf_counter()
    pct, qc = _contrast(white, topology.evaluate_tensor(white), thick, volume, matrix, cortex)
    pct_text = _contrast_stats(groups, names, area, pct, hemi, root.name)
    hdr = raw.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr.set_data_shape((len(white), 1, 1))
    hdr["fov"] = len(white)
    nib.save(nib.MGHImage(pct.cpu().numpy()[:, None, None], None, header=hdr), surf/f"{hemi}.w-g.pct.mgh")
    (stats/f"{hemi}.w-g.pct.stats").write_text(pct_text)
    torch.cuda.synchronize(device)
    end = perf_counter()
    return {"vertices": len(white), "pial_regions": n, "curvature_indices": indices, "contrast_qc": qc,
            "seconds": {"read_and_topology": ready-started, "pial": after_pial-ready,
                        "curvature": after_curv-after_pial, "contrast": end-after_curv, "total": end-started}}


@torch.inference_mode()
def run_more_metrics(root, device):
    """从已有的 FNIT 表面生成双侧 8 个文件。root 是被试目录，device 为 cuda:N。"""
    start = perf_counter()
    root = Path(root)
    target = torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("device must be cuda:N")
    outputs = [f"{d}/{h}.{suffix}" for h in _HEMIS for d, suffix in
               (("surf", "w-g.pct.mgh"), ("stats", "aparc.pial.stats"),
                ("stats", "curv.stats"), ("stats", "w-g.pct.stats"))]
    if any((root/path).exists() for path in outputs):
        raise FileExistsError("Use a new subject directory without the eight target files")
    orig = nib.load(root/"mri/orig.mgz")
    source = next(p for p in ("rawavg.mgz", "brain.mgz", "orig.mgz") if (root/"mri"/p).is_file())
    raw = nib.load(root/"mri"/source)
    if len(raw.shape) != 3 or len(orig.shape) != 3:
        raise ValueError("expected 3D rawavg and orig")
    (root/"stats").mkdir(exist_ok=True)
    with torch.cuda.device(target), torch.autocast("cuda", enabled=False):
        volume = _tensor(raw.dataobj, target)
        matrix = _affine(raw, orig, target)
        report = {h: _one(root, h, target, raw, volume, matrix) for h in _HEMIS}
    return {"device": str(target), "contrast_source": f"mri/{source}", "outputs": outputs,
            "hemispheres": report, "total_seconds": perf_counter()-start,
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "pial_header": "regional ten-column statistics and cortical surface totals only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = run_more_metrics(args.subject_dir, args.device)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    if args.report:
        args.report.write_text(text)
    print(text, end="")
