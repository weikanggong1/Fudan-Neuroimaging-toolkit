"""GPU 体素化与组织标签更新。只读自产 orig.mgz 的几何头。

沿用 FNIT volmask_python.py 的体素中心采样、共享边归属和半球优先级。
独立调用可写出简化的候选 aseg。整例使用 return_tensor=True 仅写皮层带，
再由 mesh_fusion_gpu.finish_labels 使用最近点规则完成组织和脑区标签。
"""
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch


def _projected_edge(first, second, first_id, second_id, y, z, sign):
    # 以顶点编号定方向，给共享边一致的浮点运算顺序。归一绕序后
    # 同一条边只由一侧三角形拥有，避免在边和顶点处重复计数。
    forward = first_id < second_id
    low = torch.where(forward[:, None], first, second)
    high = torch.where(forward[:, None], second, first)
    value = ((low[:, 1] - y) * (high[:, 2] - z)
             - (low[:, 2] - z) * (high[:, 1] - y))
    oriented = torch.where(forward, value, -value)
    normalized = sign * oriented
    dy = sign * (second[:, 1] - first[:, 1])
    dz = sign * (second[:, 2] - first[:, 2])
    owns = (dz > 0) | ((dz == 0) & (dy < 0))
    return oriented, (normalized > 0) | ((normalized == 0) & owns)


def _inside_mesh_gpu(vertices, faces, shape):
    """CUDA 体素坐标和三角面转同设备布尔内区，返回射线诊断。"""
    nx, ny, nz = shape
    device = vertices.device
    offset = 1e-5
    xyz = vertices.to(torch.float64)
    tri = xyz[faces]
    a, b, c = tri.unbind(1)
    det = ((b[:, 1] - a[:, 1]) * (c[:, 2] - a[:, 2])
           - (c[:, 1] - a[:, 1]) * (b[:, 2] - a[:, 2]))
    lo = torch.ceil(tri[:, :, 1:].amin(1) - offset).long().clamp_min_(0)
    hi = torch.floor(tri[:, :, 1:].amax(1) - offset).long()
    hi[:, 0].clamp_max_(ny - 1)
    hi[:, 1].clamp_max_(nz - 1)
    size = (hi - lo + 1).clamp_min_(0)
    counts = torch.where(det != 0, size[:, 0] * size[:, 1], 0)
    ends = counts.cumsum(0)
    n_pairs = int(ends[-1].item())
    if n_pairs == 0:
        raise ValueError("mesh has no nondegenerate projected ray candidates")
    # 末格收纳最后一个体素以右的交点，保证视野边缘也能检查奇偶。
    events = torch.zeros((ny * nz * (nx + 1),), dtype=torch.int32, device=device)
    for start in range(0, n_pairs, 1 << 20):
        pair = torch.arange(start, min(start + (1 << 20), n_pairs), device=device)
        idx = torch.searchsorted(ends, pair, right=True)
        rel = pair - ends[idx] + counts[idx]
        span = size[idx, 1]
        iy = lo[idx, 0] + rel // span
        iz = lo[idx, 1] + rel % span
        y = iy.to(torch.float64) + offset
        z = iz.to(torch.float64) + offset
        sign = det[idx].sign()
        p, q, r = tri[idx].unbind(1)
        ip, iq, ir = faces[idx].unbind(1)
        u, in_u = _projected_edge(q, r, iq, ir, y, z, sign)
        v, in_v = _projected_edge(r, p, ir, ip, y, z, sign)
        w, in_w = _projected_edge(p, q, ip, iq, y, z, sign)
        valid = in_u & in_v & in_w
        den = torch.where(valid, u + v + w, 1.0)
        x = (u * p[:, 0] + v * q[:, 0] + w * r[:, 0]) / den
        # 扫描线只在整数体素中心取值。首次满足 x_hit <= x 的体素
        # 即 ceil(x_hit)。用整数事件替代逐射线排序，保留同格多次交叉。
        k = torch.where(valid, x, 0.0).ceil().clamp_(0, nx).long()
        slot = (iy * nz + iz) * (nx + 1) + k
        events.scatter_add_(0, slot, valid.int())
    scan = events.view(ny, nz, nx + 1).cumsum(-1, dtype=torch.int32)
    totals = scan[:, :, -1]
    odd = int((totals & 1).sum().item())
    if odd:
        raise ValueError(f"{odd} rays have odd crossing counts; check mesh closure")
    inside = ((scan[:, :, :nx] & 1) != 0).permute(2, 0, 1).contiguous()
    report = {"projected_candidates": n_pairs, "odd_rays": odd,
              "intersections": int(totals.sum().item()),
              "max_crossings_per_ray": int(totals.max().item()),
              "inside_voxels": int(inside.sum().item())}
    if not report["inside_voxels"]:
        raise ValueError("mesh enclosed no voxels on the requested grid")
    return inside, report


def _tissue_labels(aparc, ribbon_image):
    # 只改大脑皮层、脑白质及背景。保留脑室、深灰质、小脑、胼胝体、
    # 脑干和低信号标签。输入约定为标准单幅 aparc+aseg 编码。
    cortical = ((aparc == 3) | (aparc == 42)
                | ((aparc >= 1000) & (aparc < 3000)))
    white = ((aparc == 2) | (aparc == 41)
             | ((aparc >= 3000) & (aparc < 5000)))
    mutable = (aparc == 0) | cortical | white
    updated = torch.where(mutable, ribbon_image.to(torch.int32), aparc)
    changed = updated != aparc
    report = {"changed_voxels": int(changed.sum().item()),
              "protected_voxels": int((~mutable).sum().item()),
              "protected_changed": int((changed & ~mutable).sum().item()),
              "background_filled": int((changed & (aparc == 0)).sum().item()),
              "cleared_outside": int((changed & (ribbon_image == 0)).sum().item()),
              "policy": "ribbon updates background, 2/3/41/42 and standard cortical/WM parcels; other labels retained"}
    return updated, report


@torch.no_grad()
def ribbon(white, pial, faces, aparc, directory, *, return_tensor=False):
    """从左右半球表面生成 lh.ribbon、rh.ribbon、ribbon 及组织级 aseg。

    white、pial 为 CUDA float32 [2,V,3]，左侧在前，坐标为 tkReg RAS 毫米。
    faces 为两侧共用的 CUDA int64 [F,3] 零起始三角面。aparc 为同卡
    int32 [256,256,256] 的 LIA aparc+aseg。directory 为被试根目录。
    只读取 mri/orig.mgz 的图像头，返回 JSON 可序列化的计数、路径和耗时。
    """
    start = time.perf_counter()
    if not all(isinstance(t, torch.Tensor) and t.is_cuda and t.device == white.device
               for t in (white, pial, faces, aparc)):
        raise ValueError("all inputs must be CUDA tensors on one device")
    if (white.ndim != 3 or white.shape[0] != 2 or white.shape[2] != 3
            or white.shape != pial.shape or white.dtype != torch.float32
            or pial.dtype != torch.float32 or white.shape[1] < 4):
        raise ValueError("white and pial must be float32 [2,V,3] in tkReg RAS")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype != torch.long or not len(faces):
        raise ValueError("faces must be nonempty int64 [F,3]")
    if aparc.shape != (256, 256, 256) or aparc.dtype != torch.int32:
        raise ValueError("expected the conformed int32 256-cubed aparc+aseg")
    if not bool(torch.isfinite(white).all() & torch.isfinite(pial).all()):
        raise ValueError("nonfinite surface coordinates")
    if bool((faces.min() < 0) | (faces.max() >= white.shape[1])):
        raise ValueError("out-of-range face vertex")
    mri = Path(directory) / "mri"
    orig = nib.load(str(mri / "orig.mgz"))
    if not isinstance(orig, nib.MGHImage) or orig.shape != tuple(aparc.shape):
        raise ValueError("orig.mgz must be the matching conformed grid")
    device = white.device
    # MGH 的 vox2ras_tkr 是互相正交的带尺度轴，可直接作逆变换。
    tkr = torch.as_tensor(orig.header.get_vox2ras_tkr().copy(), device=device, dtype=torch.float64)
    axes = tkr[:3, :3]
    scale2 = axes.square().sum(0)
    if not bool(torch.isfinite(tkr).all() & (scale2 > 0).all()):
        raise ValueError("invalid tkReg voxel geometry")
    result = {"device": str(device), "method": "CUDA deterministic integer scanline parity",
              "shape": [int(v) for v in aparc.shape], "voxel_offset_yz": 1e-5,
              "surfaces": {}, "outputs": {}}
    hemispheres = []
    for side, name in enumerate(("lh", "rh")):
        masks = []
        for key, surface in (("white", white), ("pial", pial)):
            voxel = ((surface[side].double() - tkr[:3, 3]) @ axes) / scale2
            mask, details = _inside_mesh_gpu(voxel.float(), faces, tuple(aparc.shape))
            result["surfaces"][name + "." + key] = details
            masks.append(mask)
        wm, outer = masks
        gray = outer & ~wm
        labels = (wm.to(torch.uint8) * (2 if side == 0 else 41)
                  + gray.to(torch.uint8) * (3 if side == 0 else 42))
        result[name] = {"gray_voxels": int(gray.sum().item()),
                        "white_outside_pial": int((wm & ~outer).sum().item())}
        hemispheres.append(labels)
    left, right = hemispheres
    merged = torch.where(left != 0, left, right)
    if bool(merged[0, 0, 0] != 0):
        raise ValueError("ribbon foreground at grid origin")
    result["hemisphere_overlap_voxels"] = int(((left != 0) & (right != 0)).sum().item())
    if not return_tensor:
        aseg, result["aseg"] = _tissue_labels(aparc, merged)
    torch.cuda.synchronize(device)
    result["before_write_seconds"] = time.perf_counter() - start
    images = [("lh.ribbon", (left == 3).byte()), ("rh.ribbon", (right == 42).byte()),
              ("ribbon", merged)]
    if not return_tensor:
        images.append(("aseg", aseg))
    for name, data in images:
        header = orig.header.copy()
        header.set_data_dtype(np.int32 if name == "aseg" else np.uint8)
        path = mri / (name + ".mgz")
        nib.save(nib.MGHImage(data.cpu().numpy(), orig.affine, header=header), str(path))
        result["outputs"][name] = "mri/" + path.name
    result["total_seconds"] = time.perf_counter() - start
    return (result, merged) if return_tensor else result
