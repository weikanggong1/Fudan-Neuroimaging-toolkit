"""从 conformed 强度图、分割和 ribbon 计算研究版 WM 与半球填充。"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from .edit_wm_aseg_torch import (
    _dilate, add_aseg_wm_below_hippocampus_torch, apply_late_wm_edits_torch,
    spackle_wm_superior_to_mtl_torch,
)
from .fill_aseg_python import _ERASE, _LEFT, _RIGHT, _WMSA
from .mri_segment import intensity_segmentation, mask_white_labels
from .mri_segment_histogram_torch import histogram_segmentation_torch
from .pretess_python import _CORNER_SIGNS, _EDGE_AXES, _ZERO, _add, _corners, _origin_limits


def _has(image, values):
    mask = torch.zeros_like(image, dtype=torch.bool)
    for value in values:
        mask |= image == value
    return mask


def _neighbors6(mask):
    count = torch.zeros_like(mask, dtype=torch.uint8)
    for axis in range(3):
        count.narrow(axis, 1, mask.shape[axis]-1).add_(mask.narrow(axis, 0, mask.shape[axis]-1))
        count.narrow(axis, 0, mask.shape[axis]-1).add_(mask.narrow(axis, 1, mask.shape[axis]-1))
    return count


def _count27(mask):
    # 3 x 3 x 3 separable box sum of binary values, integer and exact.
    x = mask.byte()
    for axis in range(3):
        y = x.clone()
        y.narrow(axis, 1, x.shape[axis]-1).add_(x.narrow(axis, 0, x.shape[axis]-1))
        y.narrow(axis, 0, x.shape[axis]-1).add_(x.narrow(axis, 1, x.shape[axis]-1))
        x = y
    return x


def _median_planes(image, labels, low, high):
    """Resolve ambiguous labels from the FNIT 22-plane median profiles."""
    from .mri_segment import _plane_bases

    device = image.device
    normals, first, second = [torch.as_tensor(v, device=device) for v in _plane_bases()]
    normals = F.normalize(normals, dim=1)
    offset = torch.arange(-2, 3, device=device, dtype=torch.float32)
    ray = torch.arange(-12, 13, device=device, dtype=torch.float32) * .25
    source = image[None, None].double()
    result = labels.clone()
    bounds = normals.new_tensor(image.shape, dtype=torch.float64) - 1
    for xyz in torch.nonzero(labels == 128).split(8192):
        if not len(xyz):
            continue
        center = xyz.float()
        base = center[:, None, None] + second[None, :, None, :] * offset[:, None]
        grid = base[:, :, :, None] + first[None, :, None, None, :] * offset[:, None]
        ijk = (grid.double()+.5).floor().clamp_min_(0).minimum(bounds).long()
        values = image[tuple(ijk.unbind(4))].flatten(2).int()
        mean = (values.sum(-1).double()/25).float()
        variance = (values.square().sum(-1).double()/25).float()-mean.square()
        best = variance.argmin(1)
        mid = center[:, None] + normals[best, None, :] * ray[:, None]
        base = mid[:, :, None] + second[best, None, None, :] * offset[:, None]
        coords = base[:, :, :, None] + first[best, None, None, None, :] * offset[:, None]
        sample = (coords.flatten(2, 3).double() * (2/bounds)-1).flip(-1)
        data = F.grid_sample(source, sample[None], mode="bilinear", padding_mode="border",
                             align_corners=True)[0, 0].float()
        # CUDA median(dim) also emits a non-deterministic tie index.
        med = data.sort(dim=-1, stable=True).values[..., 12]
        center_value = med[:, 12]
        row = torch.arange(len(med), device=device)
        def nearest(condition, fallback):
            idx = torch.where(condition, ray.abs(), 1000.).argmin(1)
            idx = torch.where(condition.any(1), idx, fallback)
            return ray[idx].abs(), med[row, idx]
        dw, iw = nearest(med >= high, med.argmax(1))
        dg, ig = nearest(med <= low, med.argmin(1))
        white = ((dw < dg-.75) | ((dg >= dw-.75) & (dw <= 2.)
                 & ((iw-center_value).abs() <= (ig-center_value).abs())))
        white = (center_value >= high) | ((center_value > low) & white)
        result[tuple(xyz.T)] = torch.where(white, 255, 1).byte()
    return result


def _border_refine(image, labels, low, high):
    """Multiscale FNIT border likelihood, with integral volumes on CUDA."""
    clear = labels == 255
    gray = labels == 1
    w, g = clear & _dilate(gray), gray & _dilate(clear)
    points = torch.nonzero((image.float() > low) & (image.float() < high))
    intensity = image.int()
    values = intensity[tuple(points.T)].float()
    corners = points.new_tensor([[1,1,1], [0,1,1], [1,0,1], [1,1,0],
                                 [0,0,1], [0,1,0], [1,0,0], [0,0,0]])
    coeff = points.new_tensor([1,-1,-1,-1,1,1,1,-1])
    prefix, center = [], []
    for a in (w, w*intensity, w*intensity.square(), g, g*intensity):
        center.append(a[tuple(points.T)].long())
        prefix.append(F.pad(a.long(), (1,0,1,0,1,0)).cumsum(0).cumsum(1).cumsum(2))
    def classify(rows, window):
        idx = points[rows, None, :] - window//2 + corners * window
        idx = idx.clamp_min_(0).minimum(points.new_tensor(image.shape))
        count, total, square, gc, gs = [
            (table[tuple(idx.unbind(2))]*coeff).sum(1)-seed[rows]
            for table, seed in zip(prefix, center)]
        mw = torch.where(count > 0, (total.double()/count).float(), 1.)
        mg = torch.where(gc > 0, (gs.double()/gc).float(), 1.)
        var = torch.where(count > 0, (square.double()/count).float()-mw.square(), 1.)
        # The source uses the white variance for both conditional densities.
        pw = (-(values[rows]-mw).square()/(2*var)).double().exp().float()
        pg = (-(values[rows]-mg).square()/(2*var)).double().exp().float()
        mass = pw+pg
        return pw/mass, torch.where(mass.abs() >= torch.finfo(torch.float32).eps, pg/mass, pg)
    pw, pg = classify(slice(None), 13)
    chosen = pg > pw
    multi = torch.where(torch.where(pw >= pg, pw, pg) < .7)[0]
    if len(multi):
        probs = [classify(multi, size) for size in (5, 9, 13, 17)]
        chosen[multi] = sum(pair[1] for pair in probs) > sum(pair[0] for pair in probs)
    result = labels.clone()
    result[tuple(points.T)] = torch.where(chosen, 1, 255).byte()
    return result


def _direction_filter(masked, low, high):
    """Apply the FNIT signed gradient consistency test in its original order."""
    image = F.pad(masked[None, None].float(), (1,)*6, mode="replicate")[0, 0]
    def grad(points, axis):
        a = points + points.new_tensor(axis)
        b = points - points.new_tensor(axis)
        def at(coords):
            return image[tuple(coords.unbind(-1))]
        side = points.new_tensor((0,1,0) if axis[0] else (1,0,0))
        first = (2*at(a)+at(a-side)) if axis[0] else (2*at(a-side)+at(a))
        last = (2*at(b)+at(b-side)) if axis[0] else (2*at(b-side)+at(b))
        return (first+at(a+side)-last-at(b+side))*.125
    delta = torch.tensor([(x,y,z) for z in (-1,0,1) for y in (-1,0,1)
                          for x in (-1,0,1)], device=masked.device)
    result = masked.clone()
    for xyz in torch.nonzero((masked.float() >= low) & (masked.float() <= high)).split(32768):
        if not len(xyz):
            continue
        p = (xyz[:, None]+delta).clamp_min_(0).minimum(xyz.new_tensor(masked.shape)-1)+1
        gx, gy, gz = (grad(p, axis) for axis in ((1,0,0),(0,1,0),(0,0,1)))
        u, v, w = gx[:, 13:14], gy[:, 13:14], gz[:, 13:14]
        dot = delta[:, 0]*u + delta[:, 1]*v + delta[:, 2]*w
        products = dot * (gx*u + gy*v + gz*w)
        direction = sum(products.unbind(1))
        result[tuple(xyz[direction > 0].T)] = 0
    return result


def _prune_strands(mask):
    """Prune until every remaining voxel has at least two face neighbors."""
    for iteration in range(256):
        drop = mask & (_neighbors6(mask) < 2)
        if not drop.any():
            return mask, iteration
        mask &= ~drop
    raise RuntimeError("WM strand pruning did not converge")


def _suppress_bright(image, mask):
    nonwhite = (~mask) & (image > 125) & (_count27(mask) < 13)
    close = ~_dilate(~_dilate(nonwhite))
    return mask & ~(close | (_dilate(close) & (image >= 100)))


def _segment(image, aseg=None):
    def classify(lower, upper):
        options = dict(wm_low=lower, wm_hi=125, gray_hi=upper)
        labels = intensity_segmentation(image, **options)
        return histogram_segmentation_torch(image, labels, **options, batch_size=8192)

    # mri_segment.detect_intensity_thresholds 的边界样本与总体方差。
    first = classify(79, 99)
    white, gray = first == 255, first == 1
    w = image[white & _dilate(gray) & (image >= 70)].double()
    g = image[gray & _dilate(white) & (image >= 30) & (image <= 110)].double()
    if not len(w) or not len(g):
        raise ValueError("empty WM/GM border on normalized T1")
    wm, gm, sw, sg = (x.float() for x in (w.mean(), g.mean(), w.std(correction=0), g.std(correction=0)))
    low = float(gm+sg)
    high = float(torch.minimum(gm+2*sg, wm-1))
    labels = classify(low, high)
    bright = (image > 125) & (image <= 125+sw)
    restore = bright & (_count27((image >= low) & (image <= 125)) >= 9)
    if aseg is not None:
        # Keep the v16 local rule in unassigned space and CSF. A border
        # likelihood there can join bright peripheral tissue to cortex.
        decision = (image.float() >= (low+high)*.5) | (_count27(labels == 255) >= 9)
        local_labels = torch.where(labels == 128, torch.where(decision, 255, 1).byte(), labels)
        local = mask_white_labels(image, local_labels)
        local[restore] = image[restore]
        support, _ = _prune_strands(_suppress_bright(image, local >= 5))
        local.masked_fill_(~support, 0)
    labels = _median_planes(image, labels, low, high)
    labels = _border_refine(image, labels, low-5, high)
    result = mask_white_labels(image, labels)
    result[restore] = image[restore]
    result = _direction_filter(result, low-5, high)
    mask, i = _prune_strands(result >= 5)
    result.masked_fill_(~_suppress_bright(image, mask), 0)
    if aseg is not None:
        result = torch.where((aseg == 0) | (aseg == 24), local, result)
    return result, {
        "wm_low": low, "gray_hi": high, "prune_passes": i,
        "wm_mean": float(wm), "wm_std": float(sw), "gm_mean": float(gm), "gm_std": float(sg)}


def _edit(initial, aseg, ento, ribbon, brain, low):
    result = initial.clone()
    cortex = _has(aseg, (3, 42))
    wm = _has(aseg, (2, 41))
    # 皮层附近允许白质面支持的部分容积体素。保留深部 WM 的强度编码。
    near = _dilate(cortex)
    inside = _has(ribbon, (2, 41))
    result[(~near & _has(aseg, (6, 7, 8, 45, 46, 47, 85))) | ((aseg == 0) & ~_dilate(aseg != 0))] = 0
    result[(wm | cortex) & ~inside & (brain.float() < low)] = 0
    partial = (result < 5) & wm & inside & (brain.float() >= low-5)
    result[partial] = 250
    # 对脑室和皮层下团块按 mri_edit_wm_with_aseg 规则补入。
    deep = _has(aseg, (4, 43, 10, 49, 11, 50, 12, 51, 13, 52, 26, 58, 28, 60, 30, 62))
    result[deep & (result < 5)] = 250
    result = add_aseg_wm_below_hippocampus_torch(result, aseg)
    result = spackle_wm_superior_to_mtl_torch(result, aseg)
    return apply_late_wm_edits_torch(result, aseg, ento, initial, fill_seg_wm=True)


def _repair(edited, norm):
    """并行版 pretess 三组局部规则，方向之间顺序更新，同方向同时提交。"""
    mask = (edited >= 5).permute(2, 1, 0).contiguous()
    values = norm.permute(2, 1, 0).contiguous().short()
    configs = [((_ZERO, _add(a, b), a, b), "edge") for a, b in _EDGE_AXES]
    configs += [(_corners(z, y), kind) for kind in ("foreground","background") for z, y in _CORNER_SIGNS]
    for iteration in range(100):
        changed = False
        for offsets, kind in configs:
            lower, upper = _origin_limits(mask.shape, offsets)
            windows = [mask[tuple(slice(l+d, h+d) for l, h, d in zip(lower, upper, off))] for off in offsets]
            if kind == "edge":
                a, b, c, d = windows
                pick = a & b & ~c & ~d
            else:
                a, b, x, y, z, xy, xz, yz = windows
                if kind == "foreground":
                    pick = a & b & ~((x & (xy | xz)) | (y & (yz | xy)) | (z & (xz | yz)))
                else:
                    pick = ~a & ~b & x & y & z & xy & xz & yz
            q = pick.nonzero()
            if not len(q):
                continue
            changed = True
            xyz = q[:, None, :] + q.new_tensor(lower) + q.new_tensor(offsets)
            intensity = values[tuple(xyz.unbind(2))]
            if kind == "foreground":
                paths = q.new_tensor([(2, 5), (2, 6), (3, 7), (3, 5), (4, 6), (4, 7)])
                winner = paths[intensity[:, paths].sum(2).argmax(1)]
            else:
                i = 2 if kind == "edge" else 0
                winner = (i + (intensity[:, i] <= intensity[:, i+1]).long())[:, None]
            targets = xyz.gather(1, winner[:, :, None].expand(-1, -1, 3)).flatten(0, 1)
            mask[tuple(targets.T)] = True
        if not changed:
            break
    else:
        raise RuntimeError("parallel pretess did not converge")
    added = mask.permute(2, 1, 0) & (edited < 5)
    return edited.masked_fill(added, 215), {"iterations": iteration, "new_voxels": int(added.sum())}


def _components(mask, connectivity):
    """稀疏无向边上并查集，按较小编号合并和路径压缩，直至所有边同根。"""
    padded = F.pad(mask.contiguous(), (1, 1, 1, 1, 1, 1))
    points = padded.flatten().nonzero().flatten()
    n = len(points)
    root = torch.arange(n, device=mask.device)
    lookup = torch.full((padded.numel(),), -1, device=mask.device, dtype=torch.int32)
    lookup[points] = root.int()
    offsets = [a*padded.stride(0)+b*padded.stride(1)+c for a,b,c in product((-1, 0, 1), repeat=3)
               if (a,b,c) > (0,0,0) and abs(a)+abs(b)+abs(c) <= (2 if connectivity == 18 else 1)]
    neighbors = lookup[points[:, None]+points.new_tensor(offsets)]
    i, j = (neighbors >= 0).nonzero(as_tuple=True)
    j = neighbors[i,j].long()
    for _ in range(64):
        a, b = root[i], root[j]
        if torch.equal(a, b):
            return root
        root.scatter_reduce_(0, torch.maximum(a,b), torch.minimum(a,b), reduce="amin")
        while True:
            compressed = root[root]
            if torch.equal(compressed, root):
                break
            root = compressed
    raise RuntimeError("component labels did not converge")


def _largest_fill(mask):
    """18 连通最大前景。任一方向直通边界的背景一定不是孔洞。"""
    root = _components(mask, 18)
    if not len(root):
        raise ValueError("empty hemisphere")
    labels = torch.zeros_like(root, dtype=torch.int32).scatter_add_(0, root, torch.ones_like(root, dtype=torch.int32))
    main = torch.zeros_like(mask)
    main[mask] = root == labels.argmax()
    possible = ~main
    byte = main.byte()
    for axis, size in enumerate(mask.shape):
        grid = [1, 1, 1]
        grid[axis] = size
        idx = torch.arange(size, device=mask.device).reshape(grid)
        first = byte.argmax(axis, keepdim=True)
        last = size-1 - byte.flip((axis,)).argmax(axis, keepdim=True)
        possible &= (idx > first) & (idx < last) & byte.amax(axis, keepdim=True).bool()
    if possible.any():
        root = _components(possible, 6)
        exterior = (_neighbors6(~(main | possible)) > 0)[possible]
        leak = torch.zeros(len(root), dtype=torch.int32, device=mask.device)
        leak.scatter_reduce_(0, root, exterior.int(), reduce="amax")
        main[possible] = leak[root] == 0
    return main


def _fill(wm, seg, ribbon):
    active = ((wm >= 5) | _has(seg, (25, 57, *_WMSA))) & ~_has(seg, _ERASE) & (wm != 1)
    left, right = _has(seg, _LEFT), _has(seg, _RIGHT)
    unknown = ~(left | right)
    left |= unknown & _has(ribbon, (2, 3))
    right |= unknown & _has(ribbon, (41, 42))
    # 余下的中线和未标注点用同步 26 邻域传播，票数相同归右。
    for rounds in range(max(seg.shape)+1):
        missing = ~(left | right)
        if not (missing & active).any():
            break
        a, b = _count27(left), _count27(right)
        left |= missing & (a > b)
        right |= missing & (b > 0) & (a <= b)
    else:
        raise RuntimeError("hemisphere propagation did not converge")
    lmask = _largest_fill(active & left)
    rmask = _largest_fill(active & right)
    filled = torch.zeros_like(wm)
    filled[rmask] = 127
    filled[lmask] = 255
    return filled, {"vote_iterations": rounds, "hole_overlap": int((lmask & rmask).sum()),
                    "left": int((filled == 255).sum()), "right": int((filled == 127).sum())}


def _restore_boundary(edited, image, aseg, ribbon, norm, low):
    """Recover bright partial-volume candidates only if connected to a filled hemisphere."""
    eligible = ((edited < 5) & (edited != 1) & ((aseg == 0) | (aseg == 24))
                & (image >= low) & (image <= 125))
    # Use the same 3³ support criterion as the intensity classifier. Never
    # change explicit exclusions or allow a detached island into the result.
    candidate = eligible & (_count27(eligible | (edited >= 5)) >= 9)
    if not candidate.any():
        return edited, {"candidates": 0, "retained": 0}
    provisional, _ = _repair(edited.masked_fill(candidate, 250), norm)
    support, _ = _fill(provisional, aseg, ribbon)
    restore = candidate & (support != 0)
    return edited.masked_fill(restore, 250), {"candidates": int(candidate.sum()),
                                              "retained": int(restore.sum())}


@torch.inference_mode()
def run_wm(root, device, *, restore_boundary=True):
    """由本例 T1 衍生图生成 WM 和双侧 filled。root 为被试目录，device 为 cuda:N。

    restore_boundary 为 True 时复核连续高信号边界，False 跳过本项复核。
    """
    start = perf_counter()
    base, target = Path(root)/"mri", torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("explicit cuda:N required")
    outputs = ("wm.seg", "wm.asegedit", "wm", "filled.auto", "filled")
    if any((base/f"{name}.mgz").exists() for name in outputs):
        raise FileExistsError("existing WM outputs: refusing to overwrite prior or manual edits")
    template = nib.load(base/"antsdn.brain.mgz")
    if template.shape != (256, 256, 256) or nib.aff2axcodes(template.affine) != ("L","I","A"):
        raise ValueError("expected 256 cubed conformed LIA")
    def read(name, labels=False):
        img = template if name == "antsdn.brain" else nib.load(base/f"{name}.mgz")
        if img.shape != template.shape or not np.allclose(img.affine, template.affine, atol=.001, rtol=0):
            raise ValueError("different grids: "+name)
        x = torch.as_tensor(np.asarray(img.dataobj, dtype=np.float32), device=target)
        if not torch.isfinite(x).all() or (x < 0).any() or (labels and (x != x.round()).any()):
            raise ValueError("invalid intensity/labels: "+name)
        if labels:
            return x.int()
        if x.max() > 255:
            raise ValueError("expected WM-normalized intensities in [0,255]")
        return x.round().byte()

    seconds = {}
    def stage(name):
        nonlocal last
        torch.cuda.synchronize(target)
        finish = perf_counter()
        seconds[name] = finish-last
        last = finish
    last = start
    with torch.cuda.device(target), torch.autocast("cuda", enabled=False):
        image, brain, norm = (read(name) for name in ("antsdn.brain", "brain", "norm"))
        aseg, ento, ribbon = (read(name, True) for name in ("aseg.presurf", "entowm", "ribbon"))
        stage("input")
        initial, thresholds = _segment(image, aseg)
        stage("segmentation")
        edited = _edit(initial, aseg, ento, ribbon, brain, thresholds["wm_low"])
        stage("edit")
        boundary = None
        if restore_boundary:
            edited, boundary = _restore_boundary(edited, image, aseg, ribbon, norm, thresholds["wm_low"])
            stage("boundary")
        wm, repair = _repair(edited, norm)
        stage("pretess")
        filled, fill = _fill(wm, aseg, ribbon)
        stage("fill")
        # 首次运行没有手工修改，两份文件记录同一自动填充结果。
        header = template.header.copy()
        header.set_data_dtype(np.uint8)
        for key, data in zip(outputs, (initial, edited, wm, filled, filled)):
            nib.save(nib.MGHImage(data.cpu().numpy(), template.affine, header=header), base/f"{key}.mgz")
        stage("write")
    return {"outputs": [f"mri/{name}.mgz" for name in outputs], "device": str(target), "seconds": seconds,
            "total_seconds": perf_counter()-start, "thresholds": thresholds, "repair": repair, "fill": fill,
            "boundary": boundary,
            "automatic_fill_only": True, "algorithm": "two FNIT histograms; 22-plane median; "
            "multiscale border likelihood and signed gradient direction; local rule in CSF/background; "
            "ribbon-assisted edits; parallel pretess; label voting; 18-connected largest, 6-connected holes"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--no-restore-boundary", action="store_true")
    args = parser.parse_args()
    report = run_wm(args.subject_dir, args.device, restore_boundary=not args.no_restore_boundary)
    text = json.dumps(report, indent=2, allow_nan=False)+"\n"
    if args.report:
        args.report.write_text(text)
    print(text, end="")
