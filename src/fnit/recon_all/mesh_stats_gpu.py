"""CUDA 统计，复用 FNIT 的脑体积、组织分割和白质分区统计规则。

参考 brain_volume_stats_python.py、segstats_aseg_python.py 和
segstats_wmparc_python.py。所有标签仅来自本次被试的分割与表面。
"""
import math
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from fnit.recon_all.segstats_aseg_python import _MEASURES


def _luts(weights_dir):
    import os
    from fnit.weights import verify_file
    from fnit.recon_all.assets import ASSET_FILES
    from fnit.recon_all.segstats_wmparc_python import _lut
    folder = weights_dir or os.environ.get("FNIT_WEIGHTS_DIR")
    if not folder:
        raise ValueError("set weights_dir or FNIT_WEIGHTS_DIR to the verified stats LUT directory")
    files = {}
    for filename in ("ASegStatsLUT.txt", "WMParcStatsLUT.txt"):
        size, digest, _ = ASSET_FILES[filename]
        path = Path(folder) / filename
        if not verify_file(path, size, digest):
            raise ValueError("missing or changed statistics asset " + filename)
        files[filename] = _lut(path)
    return files["ASegStatsLUT.txt"], files["WMParcStatsLUT.txt"]


def _load(path, like, device, integer=False):
    image = nib.load(path)
    if (image.shape != like.shape or len(image.shape) != 3
            or not np.allclose(image.affine, like.affine, atol=1e-4, rtol=0)):
        raise ValueError(f"grid mismatch: {path.name}")
    if integer and image.get_data_dtype().kind not in "iu":
        raise ValueError("label image must have integer storage")
    x = torch.as_tensor(np.asarray(image.dataobj, dtype=np.int32 if integer else np.float32),
                        device=device).contiguous()
    if integer:
        if bool((x.min() < 0) | (x.max() > 5002)):
            raise ValueError("expected nonnegative standard DK segmentation labels <=5002")
    elif not bool(torch.isfinite(x).all()):
        raise ValueError("nonfinite intensity in " + path.name)
    return x


def _border(seg, selected):
    # 六邻域决定是否做部分容积计算，保留对邻接标签的反向贡献。
    mask = torch.zeros_like(seg, dtype=torch.bool)
    keep = selected[seg]
    for axis in range(3):
        a = (slice(None),)*axis + (slice(1, None),)
        b = (slice(None),)*axis + (slice(None, -1),)
        change = (seg[a] != seg[b]) & (keep[a] | keep[b])
        mask[a] |= change
        mask[b] |= change
    return mask.nonzero().contiguous()


def _box_pairs(seg, volume, coords, ids, size):
    """每标签只在实际查询包围盒内做三次可分离 15 点求和。"""
    dev = seg.device
    group, order = ids.sort()
    unique, counts = torch.unique_consecutive(group, return_counts=True)
    start = torch.full((size, 3), max(seg.shape), dtype=torch.long, device=dev)
    stop = torch.zeros_like(start)
    key = ids[:, None].expand_as(coords)
    start.scatter_reduce_(0, key, coords, reduce="amin")
    stop.scatter_reduce_(0, key, coords, reduce="amax")
    bounds = torch.cat((unique[:, None], counts[:, None], start[unique], stop[unique]), 1).tolist()
    n = torch.empty(len(ids), dtype=torch.int32, device=dev)
    avg = torch.empty(len(ids), dtype=torch.float64, device=dev)
    # 体素中心不足 7 格时重复边界，等价于在 15³ 窗内逐点截断坐标。
    labels = F.pad(seg[None, None].float(), (7,)*6, mode="replicate")[0, 0]
    image = F.pad(volume[None, None], (7,)*6, mode="replicate")[0, 0]
    offset = 0
    for label, count, x0, y0, z0, x1, y1, z1 in bounds:
        roi = (slice(x0, x1+15), slice(y0, y1+15), slice(z0, z1+15))
        mask = (labels[roi] == label).float()
        summed = torch.stack((mask, mask * image[roi]))[None]
        for kernel in ((1, 1, 15), (1, 15, 1), (15, 1, 1)):
            summed = F.avg_pool3d(summed, kernel, stride=1, divisor_override=1)
        dest = order[offset:offset+count]
        x, y, z = coords[dest].unbind(1)
        nn, ss = summed[0, :, x-x0, y-y0, z-z0]
        n[dest] = nn.int()
        avg[dest] = ss.double() / nn.double()
        offset += count
    return n, avg


def _pv(seg, image, selected, counts):
    """以体素为单位计算部分容积，候选标签、选择和六邻域判定沿用 FNIT。"""
    points = _border(seg, selected)
    volumes = counts.double()
    if not len(points):
        return volumes, {"border": 0, "mixed": 0}
    nx, ny, nz = seg.shape
    x, y, z = points.T
    idx = (x * ny + y) * nz + z
    current, own = image.flatten()[idx], seg.flatten()[idx].long()
    del idx
    pad = F.pad(seg[None, None].float(), (1,)*6, mode="replicate").int().flatten()
    offsets = torch.arange(-1, 2, device=seg.device)
    dy, dz = ny+2, nz+2
    relative = ((offsets[:, None, None]*dy + offsets[None, :, None])*dz + offsets).flatten()
    base = ((x+1)*dy + y+1)*dz + z+1
    near = pad[base[:, None] + relative]
    direct = near[:, [4, 10, 12, 14, 16, 22]]
    ordered = near.sort(dim=1).values
    flags = torch.ones_like(ordered, dtype=torch.bool)
    flags[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    row, col = flags.nonzero(as_tuple=True)
    ids = ordered[row, col].long()
    del ordered, flags, near, pad, col, base
    n, mean = _box_pairs(seg, image, points[row], ids, len(counts))
    own_mean = torch.empty_like(current, dtype=torch.float64)
    same = ids == own[row]
    own_mean[row[same]] = mean[same]
    # 源实现使用 float32 检查强度两侧，数量相同时优先较小标签。
    eligible = ((mean - current[row]).float() * (own_mean-current).float()[row]) < 0
    rank = torch.where(eligible, n.long()*len(counts)-ids, 0)
    best = torch.zeros_like(own).scatter_reduce_(0, row, rank, reduce="amax")
    take = eligible & (rank == best[row])
    r = row[take]
    other = ids[take]
    opposite = mean[take]
    # 采用与原函数一致的 float32 分数，改为并行 float64 汇总以减少累积误差。
    own_frac = ((current[r].double()-opposite)/(own_mean[r]-opposite)).float().clamp(0, 1)
    delta = (1-own_frac).double()
    volumes.scatter_add_(0, own[r], -delta)
    local = (direct[r] == other[:, None]).any(1)
    volumes.scatter_add_(0, other[local], delta[local])
    return volumes, {"border": len(points), "mixed": len(r), "candidate_pairs": len(ids)}


def _statistics(seg, image, names, voxel, keep_empty):
    size = max(max(names), int(seg.max().item())) + 1
    active = torch.zeros(size, dtype=torch.bool, device=seg.device)
    active[list(names)] = True
    present = seg > 0
    key = seg[present].long()
    value = image[present].double()
    counts = key.new_zeros((size,)).scatter_add_(0, key, torch.ones_like(key))
    sums = value.new_zeros((size,)).scatter_add_(0, key, value)
    squares = torch.zeros_like(sums).scatter_add_(0, key, value.square())
    lower = torch.full_like(sums, torch.inf).scatter_reduce_(0, key, value, reduce="amin")
    upper = torch.full_like(sums, -torch.inf).scatter_reduce_(0, key, value, reduce="amax")
    mean = (sums/counts.clamp_min(1)).float()
    first = (counts.float()*mean*mean).double()
    var = (first - 2*mean.double()*sums + squares)/(counts-1).clamp_min(1)
    std = torch.where(counts > 1, var.clamp_min(0).sqrt().float(), 0)
    lower = torch.where(counts > 0, lower, 0)
    upper = torch.where(counts > 0, upper, 0)
    pv, meta = _pv(seg, image, active, counts)
    use = active if keep_empty else (active & (counts > 0))
    columns = torch.stack((torch.arange(size, device=seg.device), counts, pv*voxel,
                           mean, std, lower, upper, upper-lower), 1)
    return columns[use].tolist(), meta, counts

def _surface(path, device):
    """按 FNIT _surface_volume 的面积、单位法线和中心计算封闭表面体积。"""
    points, faces = nib.freesurfer.read_geometry(str(path))
    xyz = torch.as_tensor(points.astype(np.float64, copy=False), device=device)
    triangles = torch.as_tensor(faces.astype(np.int64, copy=False), device=device)
    a, b, c = xyz[triangles].unbind(1)
    cross = torch.linalg.cross(b-a, c-a, dim=1)
    length = ((cross[:, 0].square()+cross[:, 1].square()).float().double()
              + cross[:, 2].square()).float().double().sqrt()
    normal = (cross*torch.where(length.float() < torch.finfo(torch.float32).eps,
                                1., length.float().reciprocal())[:, None]).float()
    center = ((a+b+c).float().double()/3).float()
    dot = center*normal
    volume = ((dot[:, 0]+dot[:, 1]+dot[:, 2]).double()*length).sum()/6
    if not bool(torch.isfinite(volume) & (volume.abs() > 0)):
        raise ValueError("invalid enclosed surface volume: "+path.name)
    return volume


def _brain(root, template, seg, counts, lookup, voxel):
    device = seg.device
    valid_ids = sorted((set(lookup) | {2, 3, 41, 42}) - {0, 16, 85})
    def amount(*keys):
        return counts[[k for k in keys if k < len(counts)]].sum().double()*voxel
    surfaces = {f"{h}.{k}": _surface(root/"surf"/f"{h}.{k}", device)
                for h in ("lh", "rh") for k in ("white", "pial")}
    left = surfaces["lh.pial"].abs()-surfaces["lh.white"].abs()
    right = surfaces["rh.pial"].abs()-surfaces["rh.white"].abs()
    if bool((left < 0) | (right < 0)):
        raise ValueError("pial surface enclosed less volume than white")
    brain = amount(*valid_ids)
    supra = brain-amount(7, 8, 46, 47)
    vent = amount(4, 43, 5, 44, 31, 63)
    fluid = vent+amount(14, 15, 72, 24)
    subcort = amount(10, 49, 11, 50, 12, 51, 13, 52, 17, 53, 18, 54, 26, 58, 28, 60, 27, 59)
    callosum = amount(251, 252, 253, 254, 255)
    wm_l, wm_r = amount(2, 78)+callosum/2, amount(41, 79)+callosum/2
    values = dict(BrainSegVol=brain, BrainSegVolNotVent=brain-fluid,
                  SupraTentorialVol=supra, SupraTentorialVolNotVent=supra-fluid,
                  SubCortGrayVol=subcort, lhCortexVol=left, rhCortexVol=right,
                  CortexVol=left+right, TotalGrayVol=subcort+left+right+amount(8, 47),
                  CerebralWhiteMatterVol=wm_l+wm_r+amount(77),
                  SupraTentorialVolNotVentVox=(supra-fluid)/voxel,
                  BrainSegVolNotVentSurf=brain-fluid, VentricleChoroidVol=vent)
    xfm = root/"mri"/"transforms"/"talairach.xfm"
    extras = {}
    absent = []
    if xfm.is_file():
        lines = xfm.read_text().splitlines()
        begin = next(i for i, l in enumerate(lines) if l.strip() == "Linear_Transform =")+1
        transform = torch.tensor([[float(v) for v in row.strip(" ;").split()]
                                  for row in lines[begin:begin+3]], dtype=torch.float64, device=device)
        if transform.shape != (3, 4):
            raise ValueError("malformed talairach.xfm")
        det = torch.linalg.det(transform[:, :3])
        if not bool(torch.isfinite(det) & (det > 0)):
            raise ValueError("invalid Talairach determinant")
        extras["eTIV"] = 1948106./det
        extras["BrainSegVol-to-eTIV"] = brain/extras["eTIV"]
        hypo = (seg == 77).nonzero().double()
        affine = torch.as_tensor(template.affine, device=device, dtype=torch.float64)
        mni = transform @ affine
        l_count = ((hypo @ mni[0, :3]+mni[0, 3]) <= 0).sum()
        wm_l += l_count*voxel
        wm_r += (len(hypo)-l_count)*voxel
    else:
        absent.extend(["eTIV", "BrainSegVol-to-eTIV"])
    if xfm.is_file() or not bool(counts[77]):
        values.update(lhCerebralWhiteMatterVol=wm_l, rhCerebralWhiteMatterVol=wm_r)
    else:
        absent.extend(["lhCerebralWhiteMatterVol", "rhCerebralWhiteMatterVol"])
    mask = root/"mri"/"brainmask.mgz"
    if mask.is_file():
        values["MaskVol"] = (_load(mask, template, device)>0).sum().double()*voxel
    else:
        absent.append("MaskVol")
    if "MaskVol" in values and "eTIV" in extras:
        extras["MaskVol-to-eTIV"] = values["MaskVol"]/extras["eTIV"]
    else:
        absent.append("MaskVol-to-eTIV")
    stiv = root/"stats"/"synthseg.tiv.dat"
    if stiv.is_file():
        extras["sTIV"] = float(stiv.read_text().split()[0])
    else:
        absent.append("sTIV")
    # mri_segstats --euler uses the pre-correction meshes only. The
    # genus-zero registered or white surfaces cannot replace these inputs.
    for hemi in ("lh", "rh"):
        path = root/"surf"/f"{hemi}.orig.nofix"
        key = hemi+"SurfaceHoles"
        if path.is_file():
            from .mesh_topology_gpu import surface_holes
            extras[key] = surface_holes(path, device)
        else:
            absent.append(key)
    if "lhSurfaceHoles" in extras and "rhSurfaceHoles" in extras:
        extras["SurfaceHoles"] = extras["lhSurfaceHoles"] + extras["rhSurfaceHoles"]
    else:
        absent.append("SurfaceHoles")
    values = {k: float(v) for k, v in values.items()}
    extras = {k: float(v) for k, v in extras.items()}
    if not all(math.isfinite(v) for v in (*values.values(), *extras.values())):
        raise ValueError("nonfinite global measure")
    return values, extras, absent, {k: float(v) for k, v in surfaces.items()}


def _measures(values):
    meta = {key: (group, desc, "mm^3") for group, key, desc in _MEASURES}
    meta.update({
        "lhSurfaceHoles": ("lhSurfaceHoles", "Number of defect holes in lh surfaces prior to fixing", "unitless"),
        "rhSurfaceHoles": ("rhSurfaceHoles", "Number of defect holes in rh surfaces prior to fixing", "unitless"),
        "SurfaceHoles": ("SurfaceHoles", "Total number of defect holes in surfaces prior to fixing", "unitless"),
        "SupraTentorialVolNotVentVox": ("SupraTentorialNotVentVox", "Supratentorial volume voxel count", "unitless"),
        "BrainSegVolNotVentSurf": ("BrainSegNotVentSurf", "Brain Segmentation Volume Without Ventricles from Surf", "mm^3"),
        "eTIV": ("EstimatedTotalIntraCranialVol", "Estimated Total Intracranial Volume", "mm^3"),
        "sTIV": ("SegmentedTotalIntraCranialVol", "Segmented Total Intracranial Volume", "mm^3"),
        "BrainSegVol-to-eTIV": ("BrainSegVol-to-eTIV", "Ratio of BrainSegVol to eTIV", "unitless"),
        "MaskVol-to-eTIV": ("MaskVol-to-eTIV", "Ratio of MaskVol to eTIV", "unitless")})
    return [f"# Measure {group}, {key}, {desc}, {values[key]:.6f}, {unit}"
            for key, (group, desc, unit) in meta.items() if key in values]


def _table(subject, kind, rows, names, intensity, voxel, measures, missing):
    columns = ["Index", "SegId", "NVoxels", "Volume_mm3", "StructName"]
    columns += [intensity+s for s in ("Mean", "StdDev", "Min", "Max", "Range")]
    lines = ["# Title Segmentation Statistics", "# generating_program FNIT mesh_stats_gpu",
             "# anatomy_type volume", "# experimental_partial_output "+str(bool(missing)).lower(),
             "# subjectname "+subject, "# SegVolFile mri/"+kind+".mgz",
             "# InVolFile mri/"+intensity+".mgz", "# PVVolFile mri/"+intensity+".mgz",
             "# VoxelVolume_mm3 "+str(voxel), "# MissingGlobalMeasures "+" ".join(missing)]
    lines += _measures(measures)
    lines += [f"# NRows {len(rows)}", "# NTableCols 10", "# ColHeaders "+" ".join(columns)]
    for i, (label, count, vol, mean, std, lo, hi, span) in enumerate(rows, 1):
        lines.append(f"{i:3d} {int(label):5d} {int(count):8d} {vol:10.1f} {names[int(label)]:<32s} "
                     f"{mean:10.4f} {std:10.4f} {lo:10.4f} {hi:10.4f} {span:10.4f}")
    return "\n".join(lines)+"\n"


@torch.no_grad()
def run_stats(root, device, *, weights_dir=None):
    """生成真实可用的组织、白质和全脑测量，缺少的附加全局指标明确省略。

    root 为已有 FNIT 组织图、白质分区和表面的被试路径，device 为 cuda:N。
    weights_dir 为已核验的统计标签表目录，缺省读取 FNIT_WEIGHTS_DIR。
    """
    tick = time.perf_counter()
    root, target = Path(root), torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("expected explicit cuda:N")
    aseg_lut, wm_lut = _luts(weights_dir)
    mri = root/"mri"
    intensity_name = next((k for k in ("norm", "brain", "orig") if (mri/(k+".mgz")).is_file()), None)
    if not intensity_name:
        raise FileNotFoundError("no norm.mgz, brain.mgz or orig.mgz")
    template = nib.load(mri/"aseg.mgz")
    voxel = math.prod(float(i) for i in template.header.get_zooms()[:3])
    if not math.isfinite(voxel) or voxel <= 0:
        raise ValueError("invalid voxel size")
    intensity = _load(mri/(intensity_name+".mgz"), template, target)
    report = {"status": "experimental_partial", "device": str(target), "voxel_mm3": voxel,
              "intensity_source": intensity_name+".mgz", "uses_norm": intensity_name == "norm",
              "pv": "3x3x3 adjacent labels, 15x15x15 class means, ordered count ties, FP64 reductions",
              "timings": {}, "tables": {}}
    tables = {}
    for kind, lut in (("aseg", aseg_lut), ("wmparc", wm_lut)):
        start = time.perf_counter()
        seg = _load(mri/(kind+".mgz"), template, target, True)
        max_id = int(seg.max().item())
        names = {k: v for k, v in lut.items() if 0 < k <= max_id
                 and (kind != "aseg" or k not in (2, 3, 41, 42))}
        if not names:
            raise ValueError("no recognized labels in "+kind)
        rows, details, counts = _statistics(seg, intensity, names, voxel, kind == "aseg")
        if not rows:
            raise ValueError("empty statistics for "+kind)
        tables[kind] = rows, names
        report["tables"][kind] = dict(details, rows=len(rows), nonempty=sum(r[1] > 0 for r in rows))
        report["timings"][kind] = time.perf_counter()-start
        if kind == "aseg":
            start = time.perf_counter()
            brain, extras, missing, signed = _brain(root, template, seg, counts, aseg_lut, voxel)
            report.update(brainvol=brain, additional_measures=extras, omitted_measures=missing,
                          surface_signed_mm3=signed)
            report["timings"]["brainvol"] = time.perf_counter()-start
    output = root/"stats"
    output.mkdir(exist_ok=True)
    text = {"brainvol": "\n".join(_measures(brain))+"\n"}
    for kind, (rows, names) in tables.items():
        measures = {k: v for k, v in brain.items() if k not in
                    ("SupraTentorialVolNotVentVox", "BrainSegVolNotVentSurf")}
        if kind == "wmparc":
            measures = {k:v for k,v in measures.items() if "WhiteMatter" in k or k in
                        ("MaskVol", "VentricleChoroidVol")}
        measures.update({k:v for k,v in extras.items() if kind == "aseg" or k in ("eTIV", "sTIV")})
        text[kind] = _table(root.name, kind, rows, names, intensity_name, voxel, measures, missing)
    for kind, contents in text.items():
        (output/(kind+".stats")).write_text(contents, encoding="utf-8")
    report["outputs"] = ["stats/"+k+".stats" for k in text]
    if not report["omitted_measures"]:
        report["status"] = "experimental"
    report["total_seconds"] = time.perf_counter()-tick
    return report
