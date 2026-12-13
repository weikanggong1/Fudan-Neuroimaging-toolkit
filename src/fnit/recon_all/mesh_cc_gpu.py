"""CUDA 胼胝体五分区候选，复用 FNIT mri_cc_*_python.py 的解剖规则。

扩展模式用本次归一化的 uint8 norm，默认快速模式用构像后的 T1。切面主轴采用并行
协方差归约，角度搜索以四分之一度整数步数控制。无磁盘访问和原程序调用。
"""
import math
import time

import torch
import torch.nn.functional as F


def _expand(mask, radius):
    result = mask.float()[None, None]
    for axis in range(3):
        sizes = tuple(2 * radius + 1 if j == axis else 1 for j in range(3))
        pads = tuple(radius if j == axis else 0 for j in range(3))
        result = F.max_pool3d(result, sizes, stride=1, padding=pads)
    return result[0, 0] > 0


def _principal(points, midline):
    if len(points) < 3:
        raise ValueError("not enough points for callosal PCA")
    center = points.double().mean(0)
    vec = (points.double() - center) * (1 if midline else 100)
    # PyTorch 的小对称矩阵分解在 CUDA 上运行，保持 TF32 全局策略。
    cov = ((vec.T @ vec) / (len(points) * (1 if midline else 100))).float()
    _, e = torch.linalg.eigh(cov)
    v = e[:, 0] if midline else e.index_select(1, e[2].abs().argmax().reshape(1))[:, 0]
    return center, torch.where(v[0 if midline else 2] < 0, -v, v).double()


def _plane(labels):
    near = _expand(labels == 3, 2) & _expand(labels == 42, 2)
    center, normal = _principal(near.nonzero(), True)
    center[1:] = center[1:].trunc()
    left = (labels == 2) | (labels == 3)
    right = (labels == 41) | (labels == 42)
    left_rows, right_rows = left.any((1, 2)).nonzero(), right.any((1, 2)).nonzero()
    if not len(left_rows) or not len(right_rows):
        raise ValueError("missing bilateral cortical or WM labels")
    a, b = int(left_rows[0].item()), int(right_rows[-1].item())
    xmin, xmax = min(a, b) - 1, max(a, b) + 1
    xoff = max(0, xmin - 1)
    region = (left | right)[xoff:xmax+1].nonzero()
    region[:, 0] += xoff
    isleft = left[tuple(region.T)]
    pos = region.double()
    pos[:, 1:] -= center[1:]
    signed = torch.where(isleft, -1, 1).int()
    lcount = isleft.sum(dtype=torch.int32)
    bestscore = int((((pos - center.new_tensor([1., 0., 0.])*center[0]) @ normal)
                    * (-signed) > .5).sum().item())
    zinit = -normal[1].clamp(-1, 1).asin()
    yinit = (normal[2]/zinit.cos()).clamp(-1, 1).asin()
    step = math.pi / 720.0
    if bool(normal[0] < .5):
        raise ValueError("midline orientation incompatible with conformed LIA")
    # 正半轴上的左侧点在 x 阈值增大时少投一票，右侧则增加一票。
    # 累加整数票数一次得到每个角度的所有整数切面分数。
    best_y, best_z, zidx = 0, 0, -28
    width = xmax - xmin + 1
    candidates = torch.arange(57, device=labels.device)
    evaluations = 0
    while zidx <= best_z + 28:
        start = best_y - 28
        while start <= best_y + 28:
            if abs(start) > 180 or abs(zidx) > 180:
                raise ValueError("unexpected midline search range")
            yi = candidates + start
            cy, sy = (yinit + step*yi.double()).cos().float(), (yinit + step*yi.double()).sin().float()
            zr = zinit + step*zidx
            cz, sz = zr.cos().float(), zr.sin().float()
            normals = torch.stack((cy*cz, -sz.expand_as(cy), sy*cz), dim=1).double()
            events = torch.zeros((57, width+1), device=labels.device, dtype=torch.int32)
            for offset in range(0, len(pos), 131072):
                sl = slice(offset, offset+131072)
                proj = normals @ pos[sl].T
                cut = (proj + .5*signed[sl].double()) / normals[:, :1]
                first_change = torch.where(isleft[sl], cut.ceil(), cut.floor()+1)
                votes = (first_change.long()-xmin).clamp_(0, width)
                events.scatter_add_(1, votes, signed[sl].expand_as(votes))
            scores = events[:, :width].cumsum(1, dtype=torch.int32) + lcount
            values, xs = scores.max(1)
            # 模拟原逐角度严格改进、动态更新搜索上限的顺序。
            before = torch.cat((values.new_full((1,), bestscore), values[:-1])).cummax(0).values
            wins = (values > bestscore) & (values > before)
            last = torch.where(wins, yi, -100000).cummax(0).values
            last = torch.where(last == -100000, best_y, last)
            prev = torch.cat((yi.new_full((1,), best_y), last[:-1]))
            valid = (yi <= prev + 28).int().cumprod(0).bool()
            gated = torch.where(valid, values, -1)
            pick = gated.argmax()
            summary = torch.stack((gated[pick].long(), xs[pick], yi[pick], valid.sum())).tolist()
            score, xx, yy, used = map(int, summary)
            evaluations += used
            if score > bestscore:
                center[0] = float(xmin + xx)
                bestscore, best_y, best_z = score, yy, zidx
            if used < 57:
                break
            start += 57
        zidx += 1
    yr, zr = yinit+step*best_y, zinit+step*best_z
    cy, sy, cz, sz = yr.cos().float(), yr.sin().float(), zr.cos().float(), zr.sin().float()
    rot = torch.stack((cy*cz, -sz, sy*cz, cy*sz, cz, sy*sz, -sy, torch.zeros_like(cy), cy)).view(3, 3)
    trans = (128 - (rot * center.float()).sum(1)).double()
    return rot.double(), trans, {"plane_score": bestscore, "angle_trials": evaluations,
        "plane_y_degrees": float(torch.rad2deg(yr).item()),
        "plane_z_degrees": float(torch.rad2deg(zr).item())}


def _sample(volume, matrix, trans):
    axis = torch.arange(256, device=volume.device, dtype=torch.float64)
    grid = (axis[:, None, None], axis[None, :, None], axis[None, None, :])
    valid, flat = True, 0
    for i in range(3):
        v = (grid[0] * matrix[i, 0] + grid[1] * matrix[i, 1] + grid[2] * matrix[i, 2]) + trans[i]
        valid = valid & (v >= 0) & (v <= 255)
        flat = flat * 256 + (v + 0.5).floor().int().clamp_(0, 255)
    return torch.where(valid, volume.reshape(-1)[flat], 0)


def _components(mask, slices=False):
    """稀疏 CUDA 并查集，三维六邻接或每片独立四邻接。"""
    ids = mask.reshape(-1).nonzero().flatten()
    if not len(ids):
        raise ValueError("empty callosum component")
    n = len(ids)
    edges = []
    roots = torch.arange(n, device=ids.device)
    for axis in range(1 if slices else 0, 3):
        step = math.prod(mask.shape[axis+1:])
        next_id = ids + step
        index = torch.searchsorted(ids, next_id).clamp_max_(n-1)
        found = (ids[index] == next_id) & ((ids // step) % mask.shape[axis] != mask.shape[axis]-1)
        edges.append(torch.stack((roots[found], index[found])))
    src, dst = torch.cat(edges, 1)
    for _ in range(32):
        u, v = roots[src], roots[dst]
        if torch.equal(u, v):
            break
        roots.scatter_reduce_(0, torch.maximum(u, v), torch.minimum(u, v), reduce="amin")
        roots = roots[roots]
        roots = roots[roots]
    else:
        raise ValueError("callosum connected components did not converge")
    sizes = torch.zeros_like(roots).scatter_add_(0, roots, torch.ones_like(roots))
    if slices:
        group = ids // (mask.shape[1] * mask.shape[2])
        max_sizes = roots.new_zeros((mask.shape[0],)).scatter_reduce_(0, group, sizes, reduce="amax")
        best = roots.new_full((mask.shape[0],), n)
        best.scatter_reduce_(0, group, torch.where(sizes == max_sizes[group], roots, n), reduce="amin")
        main = roots == best[group]
    else:
        main = roots == sizes.argmax()
    return ids, roots, main


def _largest(mask, slices=False):
    ids, _, main = _components(mask, slices)
    keep = torch.zeros_like(mask, memory_format=torch.contiguous_format)
    keep.view(-1)[ids] = main
    return keep


def _seed(a):
    left, right = a == 2, a == 41
    touch = (left & _expand(right, 1)) | (right & _expand(left, 1))
    best = int(touch.sum((1, 2)).argmax().item())
    if best < 6 or best > 249 or not bool(touch[best].any()):
        raise ValueError("no valid bilateral WM contact after rotation")
    wm = (left | right)[best-2:best+3]
    central = touch[best]
    for _ in range(512):
        padded = F.pad(central.float()[None, None], (1, 1, 1, 1), mode="replicate")
        count = F.avg_pool2d(padded, 3, stride=1, divisor_override=1)[0, 0]
        nxt = central | (wm[2] & (count > 1))
        if torch.equal(nxt, central):
            break
        central = nxt
    else:
        raise ValueError("WM seed growth did not converge")
    s = torch.zeros_like(wm)
    s[2] = central
    for d in (1, 2):
        adj = _expand(s, 1)
        for i in (2-d, 2+d):
            s[i] = wm[i] & adj[i]
    thick = _expand(F.pad(s, (0, 0, 0, 0, 4, 4)), 4)
    return s & _largest(thick)[4:9], best

def _remove_fornix(raw):
    """每张矢状片独立处理，形状 [5,z,y]，体素沿 y 方向形成连续段。"""
    dev = raw.device
    z = torch.arange(256, device=dev)[None, :, None]
    y = torch.arange(256, device=dev)[None, None, :]
    zmin = torch.where(raw, z, 256).amin((1, 2), keepdim=True)
    zmax = torch.where(raw, z, -1).amax((1, 2), keepdim=True)
    ymax = torch.where(raw, y, -1).amax((1, 2), keepdim=True)
    if bool((zmax < 0).any()):
        raise ValueError("empty sagittal seed slice")
    starts = raw & ~F.pad(raw[:, :, :-1], (1, 0))
    first = raw & (starts.cumsum(2) == 1)
    end = zmax - 2*((zmax-zmin)//3)
    # 从前端两行向后逐行延伸。与前一行 8 邻接的完整连续段都会被保留。
    groups = starts.reshape(-1).long().cumsum(0).view_as(raw)
    reached = raw & (z >= zmax-1)
    valid = raw & (z >= end)
    marked = torch.zeros(raw.numel()+1, dtype=torch.int32, device=dev)
    for _ in range(257):
        adjacent = F.max_pool2d(reached.float()[:, None], (1, 3), 1, padding=(0, 1))[:, 0] > 0
        add = valid & F.pad(adjacent[:, 1:], (0, 0, 0, 1))
        marked.scatter_reduce_(0, groups.flatten(), add.flatten().int(), reduce="amax")
        nxt = reached | (valid & (marked[groups] > 0))
        if torch.equal(nxt, reached):
            break
        reached = nxt
    keep = reached | first
    near = F.max_pool2d(keep.float()[:, None], (7, 1), 1, padding=(3, 0))[:, 0] > 0
    extra = raw & ~keep
    drop = extra & ~near
    # 初始充分确定的 96 可影响任何邻居。此后只允许按 z,y 正序传播。
    drop = extra & (F.max_pool2d(drop.float()[:, None], 3, 1, padding=1)[:, 0] > 0)
    for _ in range(512):
        prev = F.max_pool2d(drop.float()[:, None], (1, 3), 1, padding=(0, 1))[:, 0] > 0
        nxt = drop | (extra & (F.pad(prev[:, :-1], (0, 0, 1, 0)) | F.pad(drop[:, :, :-1], (1, 0))))
        if torch.equal(nxt, drop):
            break
        drop = nxt
    else:
        raise ValueError("fornix propagation did not converge")
    # 下缘 11 行，对连续三个保留体素后方同一列的前景做原顺序修复。
    keep = raw & ~drop
    prev3 = (F.pad(keep[:, :-1], (0, 0, 1, 0)) & F.pad(keep[:, :-2], (0, 0, 2, 0))
             & F.pad(keep[:, :-3], (0, 0, 3, 0)))
    restore = torch.where(prev3, z, -1).cummax(1).values > torch.where(~raw, z, -1).cummax(1).values
    keep |= raw & restore & (y >= ymax-10)
    removed = raw & ~keep
    hit = torch.where(removed, y, 256).amin(2, keepdim=True)
    before = keep & (y <= hit)
    count = before.sum(2, keepdim=True)
    last = torch.where(before, y, -1).amax(2, keepdim=True)
    first = torch.where(count > 1, torch.where(before, y, 256).amin(2, keepdim=True), -1)
    length = (last-first+1).double()
    has_hit = hit < 256
    n = has_hit.sum(1, keepdim=True).clamp_min(1)
    avg = (length*has_hit).sum(1, keepdim=True)/n
    var = (length.square()*has_hit).sum(1, keepdim=True)/n - avg.square()
    maximum = (avg+3*var.clamp_min(0).sqrt()).ceil().long()
    endz = torch.where(has_hit, z, 256).amin(1, keepdim=True)
    last = torch.where(keep, y, -1).amax(2, keepdim=True)
    first = torch.where(keep, y, 256).amin(2, keepdim=True)
    gap = torch.where(~keep & (y >= first) & (y < last), y, -1).amax(2, keepdim=True)
    shave = ((endz < 256) & (z >= endz-3) & (z <= endz)
             & (keep.sum(2, keepdim=True) >= 2) & (last-first+1 >= maximum))
    cutoff = torch.where(gap > first, gap, first+maximum-1)
    return _largest(keep & ~(shave & (y >= cutoff)), slices=True)


def _finalize(out):
    cc = (out >= 251) & (out <= 255)
    hole = ((out[1:-1] == 2) | (out[1:-1] == 41)) & cc[:-2] & cc[2:]
    out[1:-1] = torch.where(hole, out[2:], out[1:-1])
    for label, replacement in ((254, 255), (252, 251)):
        mask = out == label
        if not bool(mask.any()):
            continue
        ids, roots, main = _components(mask)
        y = ids // 256 % 256
        ymax = torch.where(main, y, -1).amax()
        ymin = torch.full_like(roots, 256).scatter_reduce_(0, roots, y, reduce="amin")
        out.view(-1)[ids[ymin[roots] > ymax]] = replacement
    return out


@torch.no_grad()
def segment_cc(labels, t1, *, normalized=False):
    """输入同卡 CUDA (256,256,256) LIA int32 SynthSeg、uint8 强度图。

    返回新的 int32 CUDA 组织图及 JSON 可序列化的候选诊断。
    沿用强度阈值 40。normalized 标明输入是否为当次的 norm，供诊断使用。空种子或缺少双侧标记直接报错。
    """
    if (labels.shape != (256, 256, 256) or t1.shape != labels.shape
            or labels.dtype != torch.int32 or t1.dtype != torch.uint8
            or not labels.is_cuda or labels.device != t1.device):
        raise ValueError("expected co-located 256^3 int32 CUDA SynthSeg and uint8 CUDA T1")
    if bool(((labels >= 251) & (labels <= 255)).any()):
        raise ValueError("SynthSeg must not already contain CC")
    start = time.perf_counter()
    rot, trans, report = _plane(labels)
    inverse = torch.linalg.inv(rot)
    clean = torch.where(t1 >= 40, labels, 0)
    rotated = _sample(clean, inverse, -(inverse @ trans))
    seed, best = _seed(rotated)
    edited = _remove_fornix(seed.transpose(1, 2)).transpose(1, 2)
    # x 方向外填两层，以保留闭运算的边界条件。
    pad = F.pad(edited, (0, 0, 0, 0, 2, 2))
    closed = (~_expand(~_expand(pad, 1), 1))[2:7]
    points = closed.nonzero()
    center, direction = _principal(points, False)
    projected = (points.double()-center) @ direction
    middle = projected[points[:, 0] == 2]
    if not len(middle):
        raise ValueError("empty central CC after closing")
    low, high = middle.amin(), middle.amax()
    bins = ((projected-low)/((high-low+1)/5)).floor().int().clamp_(0, 4)
    values = torch.where(projected >= low-10, 251+bins, 254)
    sub = torch.zeros_like(labels, memory_format=torch.contiguous_format)
    sub[points[:, 0]+best-2, points[:, 1], points[:, 2]] = values
    pasted = _sample(sub, rot, trans)
    out = _finalize(torch.where(pasted > 0, pasted, labels).contiguous())
    counts = torch.stack([(out == i).sum() for i in range(251, 256)]).tolist()
    if not sum(counts):
        raise ValueError("no callosal voxels after inverse transform")
    report.update(best_slice=best, changed_voxels=int(sum(counts)),
                  voxel_rotation=rot.tolist(), voxel_translation=trans.tolist(),
                  label_voxels={str(i): int(v) for i, v in enumerate(counts, 251)},
                  device=str(labels.device), status="experimental",
                  intensity_source="norm" if normalized else "orig",
                  differences=([] if normalized else ["threshold applied to conformed T1 instead of norm"])
                  + ["parallel PCA reduction, CUDA eigensolver and integer angular steps"],
                  total_seconds=time.perf_counter()-start)
    return out, report
