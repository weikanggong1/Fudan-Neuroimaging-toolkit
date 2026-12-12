"""离线复核单例 FNIT 与 FreeSurfer 输出。只读输入，不运行重建。

python tools/evaluate_recon_gpu.py --candidate fnit/sub06 --reference fs/sub06 \
    --output results/sub06.json --figure results/sub06.png

两个目录都必须有 mri/orig.mgz。几何不符时拒绝跨图比较。
只读实际存在的分割、表面和分区。此处 CPU 检查不计入重建墙钟。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer as fs
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


HEMIS = ("lh", "rh")
SHAPES = ("white", "pial")
SIDES = ("candidate", "reference")
SEG = ["synthseg.rca", "aseg.presurf", "aseg", "aparc+aseg", "aparc.a2009s+aseg",
       "aparc.DKTatlas+aseg", "wmparc", "ribbon", "filled", "wm"]
GEOM_MM = 1e-3
DK34 = set("""
bankssts caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform
inferiorparietal inferiortemporal isthmuscingulate lateraloccipital lateralorbitofrontal
lingual medialorbitofrontal middletemporal parahippocampal paracentral parsopercularis
parsorbitalis parstriangularis pericalcarine postcentral posteriorcingulate precentral
precuneus rostralanteriorcingulate rostralmiddlefrontal superiorfrontal superiorparietal
superiortemporal supramarginal frontalpole temporalpole transversetemporal insula
""".split())


def grid(a, b):
    """用八个角点的最大世界坐标差衡量网格差异。"""
    s = np.array(a.shape[:3])
    corners = np.array(list(np.ndindex(2, 2, 2))) * (s - 1)
    delta = nib.affines.apply_affine(a.affine, corners) - nib.affines.apply_affine(b.affine, corners)
    mm = float(np.linalg.norm(delta, axis=1).max())
    return {"same_grid": a.shape == b.shape and mm <= GEOM_MM,
            "max_corner_difference_mm": mm, "shapes": [list(map(int, x.shape)) for x in (a, b)]}


def read_labels(img):
    x = np.asarray(img.dataobj)
    if x.ndim != 3 or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1_000_000:
        raise ValueError("expected a finite, nonnegative 3D label map")
    y = x.astype(np.int32, copy=False)
    if not np.array_equal(y, x):
        raise ValueError("noninteger segmentation")
    return y


def dice(a, b):
    """背景 0 不参与宏均值，单侧缺失的非零类记 0。"""
    na, nb = np.bincount(a.ravel()), np.bincount(b.ravel())
    n = max(len(na), len(nb))
    na, nb = (np.pad(x, (0, n - len(x))) for x in (na, nb))
    common = np.bincount(a[a == b], minlength=n)
    ids = np.flatnonzero(na + nb)[1:] if na[0] + nb[0] else np.flatnonzero(na + nb)
    per = 2.0 * common[ids] / (na[ids] + nb[ids])
    return {"n_labels": len(ids), "macro_dice": float(per.mean()) if len(ids) else None,
            "different_voxels": int(np.count_nonzero(a != b)),
            "per_label": {str(label): dict(dice=float(score), candidate=int(na[label]),
                                              reference=int(nb[label]), intersection=int(common[label]))
                          for label, score in zip(ids, per)}}


def index(triangles):
    """仅用 KD 树生成局部排列。每个节点保存全部子三角形的轴对齐包围盒。"""
    order = cKDTree(triangles.mean(1), leafsize=8).indices
    t = np.ascontiguousarray(triangles[order], dtype=np.float64)
    leaf = 1 << (len(t) - 1).bit_length()
    lo = np.full((leaf * 2, 3), np.inf)
    hi = -lo
    lo[leaf:leaf+len(t)] = t.min(1)
    hi[leaf:leaf+len(t)] = t.max(1)
    k = leaf
    while k > 1:
        lo[k//2:k] = np.minimum(lo[k:2*k:2], lo[k+1:2*k:2])
        hi[k//2:k] = np.maximum(hi[k:2*k:2], hi[k+1:2*k:2])
        k //= 2
    return t, lo, hi, order


@njit(inline="always")
def sub(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


@njit(inline="always")
def dot(a, b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


@njit(inline="always")
def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


@njit
def triangle_d2(p, t):
    """投影在三角面内时取垂距，其余取三条闭线段的最小距离。"""
    a, b, c = t[0], t[1], t[2]
    u, v, w = sub(b, a), sub(c, a), sub(p, a)
    n = cross(u, v)
    nn = dot(n, n)
    if nn > 0:
        s, q = dot(n, cross(w, v)), dot(n, cross(u, w))
        if s >= 0 and q >= 0 and s+q <= nn:
            return dot(w, n)**2 / nn
    best = np.inf
    for i in range(3):
        x = sub(p, t[i])
        e = sub(t[(i+1) % 3], t[i])
        ee = dot(e, e)
        r = min(1., max(0., dot(x, e) / ee)) if ee else 0.
        best = min(best, (x[0]-r*e[0])**2 + (x[1]-r*e[1])**2 + (x[2]-r*e[2])**2)
    return best


@njit(inline="always")
def box_d2(x, lo, hi, j):
    d = 0.
    for k in range(3):
        d += max(0., lo[j, k]-x[k], x[k]-hi[j, k])**2
    return d


@njit
def distances(points, t, lo, hi):
    """遍历所有未被真实面距离上界排除的节点。没有固定近邻数或抽样。"""
    out = np.empty(len(points))
    leaf = len(lo)//2
    stack = np.empty(64, np.int64)
    for i in range(len(points)):
        p = points[i]
        stack[0] = 1
        size, best = 1, np.inf
        while size:
            size -= 1
            j = stack[size]
            if box_d2(p, lo, hi, j) > best:
                continue
            if j >= leaf:
                best = min(best, triangle_d2(p, t[j-leaf]))
            else:
                a, b = 2*j, 2*j+1
                if box_d2(p, lo, hi, a) < box_d2(p, lo, hi, b):
                    a, b = b, a
                stack[size], stack[size+1] = a, b
                size += 2
        out[i] = np.sqrt(best)
    return out


@njit
def section(t, other, n, axis):
    """开平面两侧均有角点，返回交线在指定坐标轴的投影区间。"""
    d = np.empty(3)
    for i in range(3):
        d[i] = dot(sub(t[i], other[0]), n)
        # 共享角点在对方平面上。不能把浮点误差当作穿越。
        for j in range(3):
            if t[i, 0] == other[j, 0] and t[i, 1] == other[j, 1] and t[i, 2] == other[j, 2]:
                d[i] = 0.
    if not (min(d[0], d[1], d[2]) < 0 < max(d[0], d[1], d[2])):
        return np.inf, -np.inf
    low, high = np.inf, -np.inf
    for i in range(3):
        j = (i+1) % 3
        if d[i] == 0.:
            x = t[i, axis]
        elif d[i]*d[j] < 0:
            x = t[i, axis]+d[i]/(d[i]-d[j])*(t[j, axis]-t[i, axis])
        else:
            continue
        low, high = min(low, x), max(high, x)
    return low, high


@njit
def proper(a, b):
    """几何穿越指两片三角形内部交线有正长度。点、边、共面接触不计。"""
    na = cross(sub(a[1], a[0]), sub(a[2], a[0]))
    nb = cross(sub(b[1], b[0]), sub(b[2], b[0]))
    line = cross(na, nb)
    axis = 0
    if abs(line[1]) > abs(line[0]):
        axis = 1
    if abs(line[2]) > abs(line[axis]):
        axis = 2
    if line[axis] == 0.:
        return False
    l, r = section(a, b, nb, axis)
    if l >= r:
        return False
    u, v = section(b, a, na, axis)
    return min(r, v) > max(l, u)


@njit
def crossings(t, lo, hi, self_mode, other):
    """自交每对仅计一次，跨表面无面索引豁免。遍历所有重叠包围盒。"""
    leaf = len(lo)//2
    stack = np.empty(64, np.int64)
    hit_t, hit_other = np.zeros(len(t), np.bool_), np.zeros(len(other), np.bool_)
    pairs = 0
    for i in range(len(other)):
        face = other[i]
        mn = np.empty(3)
        mx = np.empty(3)
        for k in range(3):
            mn[k] = min(face[0, k], face[1, k], face[2, k])
            mx[k] = max(face[0, k], face[1, k], face[2, k])
        stack[0] = 1
        size = 1
        while size:
            size -= 1
            j = stack[size]
            if (mn[0] > hi[j, 0] or mx[0] < lo[j, 0] or mn[1] > hi[j, 1] or mx[1] < lo[j, 1]
                    or mn[2] > hi[j, 2] or mx[2] < lo[j, 2]):
                continue
            if j < leaf:
                stack[size], stack[size+1] = 2*j, 2*j+1
                size += 2
            elif (not self_mode or i < j-leaf) and proper(face, t[j-leaf]):
                pairs += 1
                hit_t[j-leaf] = True
                hit_other[i] = True
    return pairs, hit_t, hit_other


def mesh_summary(x, f, tree):
    t, lo, hi, _ = tree
    vertex_count = len(x)
    edges = np.concatenate([f[:, [i, (i+1) % 3]] for i in range(3)]).astype(np.int64)
    a, b = edges.T
    key, inv, count = np.unique(np.minimum(a, b)*vertex_count + np.maximum(a, b),
                                return_inverse=True, return_counts=True)
    orientation = np.bincount(inv.ravel(), weights=np.sign(b-a))
    graph = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(vertex_count, vertex_count))
    area = 0.5*np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)
    pairs, hit_a, hit_b = crossings(t, lo, hi, True, t)
    return dict(vertices=vertex_count, faces=len(f), edges=len(key),
                euler=vertex_count-len(key)+len(f),
                components=int(connected_components(graph, directed=False, return_labels=False)),
                boundary_edges=int((count == 1).sum()), nonmanifold_edges=int((count > 2).sum()),
                inconsistent_winding_edges=int(((count == 2) & (orientation != 0)).sum()),
                degenerate_faces=int((area == 0).sum()), area_mm2=float(area.sum()),
                self_intersection_pairs=pairs, self_intersecting_faces=int((hit_a | hit_b).sum()))


def describe(d):
    return {"vertices": len(d), "mean_mm": float(d.mean()), "p50_mm": float(np.median(d)),
            "p95_mm": float(np.percentile(d, 95)), "p99_mm": float(np.percentile(d, 99)),
            "max_mm": float(d.max()), "fraction_over_1mm": float((d > 1.).mean())}


def get_surface(path):
    x, f = fs.read_geometry(path)
    if not len(x) or not len(f) or not np.isfinite(x).all() or f.min() < 0 or f.max() >= len(x):
        raise ValueError("invalid mesh: "+str(path))
    return np.ascontiguousarray(x, np.float64), np.ascontiguousarray(f, np.int32)


def read_stats(root, hemi):
    path = root / "stats" / f"{hemi}.aparc.stats"
    if not path.exists():
        return {}
    fields = ["StructName", "NumVert", "SurfArea", "GrayVol", "ThickAvg"]
    results = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("# ColHeaders"):
            fields = line.split()[2:]
        elif line.strip() and not line.startswith("#"):
            row = dict(zip(fields, line.split()))
            name = row["StructName"]
            if name in DK34:
                if name in results:
                    raise ValueError("duplicate region "+name)
                results[name] = (float(row["ThickAvg"]), float(row["SurfArea"]))
    if results and not np.isfinite(list(results.values())).all():
        raise ValueError("invalid cortical statistics")
    return results


def read_vertex_metrics(root, hemi, n):
    """同名分区逐顶点备查。与官方 stats 的口径分开报告。"""
    area = root / "surf" / f"{hemi}.area"
    thick = root / "surf" / f"{hemi}.thickness"
    cortex = root / "label" / f"{hemi}.cortex.label"
    annot = root / "label" / f"{hemi}.aparc.annot"
    values, info = {}, {}
    for key, path in [("area", area), ("thickness", thick)]:
        if path.exists():
            x = fs.read_morph_data(path).astype(np.float64)
            if (n is not None and len(x) != n) or not np.isfinite(x).all():
                raise ValueError(f"{path.name} does not match mesh or is nonfinite")
            n = len(x)
            values[key] = x
            info[key] = dict(n=n, mean=float(x.mean()), min=float(x.min()), max=float(x.max()))
    if cortex.exists():
        ids = fs.read_label(cortex)
        if np.any(ids < 0) or (n is not None and np.any(ids >= n)):
            raise ValueError("invalid cortex vertex IDs")
        info["cortex_vertices"] = len(ids)
        if "area" in values:
            info["cortex_area_mm2"] = float(values["area"][ids].sum())
        if "thickness" in values and len(ids):
            info["cortex_mean_thickness_mm"] = float(values["thickness"][ids].mean())
    if not annot.exists():
        return {}, info
    labels, _, names = fs.read_annot(annot)
    if n is not None and n != len(labels):
        raise ValueError("aparc label count does not match mesh")
    info["annotation_vertices"] = len(labels)
    if not cortex.exists() or not values:
        return {}, info
    results = {}
    for i, name in enumerate(names):
        region = name.decode()
        indices = ids[labels[ids] == i]
        if region in DK34 and len(indices):
            results[region] = (float(values["thickness"][indices].mean()) if "thickness" in values else None,
                               float(values["area"][indices].sum()) if "area" in values else None)
    return results, info


def regions(records):
    output = {}
    expected = {f"{h}.{r}" for h in HEMIS for r in DK34}
    for column, field, unit in [(0, "thickness", "mm"), (1, "area", "mm2")]:
        pair = {k: [records[s][k][column] for s in SIDES] for k in sorted(expected)
                if all(k in records[s] and records[s][k][column] is not None for s in SIDES)}
        summary = {"n": len(pair), "expected": 68, "missing": sorted(expected-set(pair)), "values": pair}
        if pair:
            ca, re = np.array(list(pair.values())).T
            nz = re > 0
            summary["mae_"+unit] = float(np.abs(ca-re).mean())
            summary["bias_"+unit] = float((ca-re).mean())
            summary["max_abs_"+unit] = float(np.abs(ca-re).max())
            summary["mape_n"] = int(nz.sum())
            if nz.any():
                summary["mape_pct"] = float(np.abs((ca[nz]-re[nz])/re[nz]).mean()*100)
            if field == "area" and re.sum() > 0:
                summary["matched_total_signed_difference_pct"] = float(100*(ca.sum()/re.sum()-1))
                summary["matched_total_abs_relative_error_pct"] = abs(summary["matched_total_signed_difference_pct"])
        output[field] = summary
    return output


def plane_segments(xyz, faces, dim, z):
    """只画穿过切片的三角形真实交线。"""
    d = xyz[:, dim]-z
    flags = d[faces] > 0
    chosen = faces[flags.any(1) & ~flags.all(1)]
    if not len(chosen):
        return np.empty((0, 2, 2))
    shifted = np.roll(chosen, -1, axis=1)
    edges = (d[chosen] > 0) != (d[shifted] > 0)
    left, right = chosen[edges], shifted[edges]
    alpha = d[left]/(d[left]-d[right])
    p = xyz[left]+alpha[:, None]*(xyz[right]-xyz[left])
    return np.delete(p, dim, axis=1).reshape(-1, 2, 2)


def figure(path, orig, meshes, maps, matched):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    have_mesh = bool(meshes)
    rows = 2 + int(bool(maps))
    fig, axes = plt.subplots(rows, 3, figsize=(11, 3.4*rows+0.7), facecolor="#101720")
    for i, (side, title) in enumerate(zip(("reference", "candidate"), ("FreeSurfer", "FNIT"))):
        canonical = nib.as_closest_canonical(orig[side])
        vox = np.asarray(canonical.dataobj)
        vmax = float(np.percentile(vox[::2, ::2, ::2], 99.9)) or 1.
        inv = np.linalg.inv(canonical.affine)
        for j, name in enumerate(("Sagittal", "Coronal", "Axial")):
            idx = vox.shape[j]//2 + (16 if j == 0 and vox.shape[0] > 64 else 0)
            ax = axes[i, j]
            ax.imshow(np.take(vox, idx, axis=j).T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
            for h in HEMIS:
                for s, color in zip(SHAPES, ("#33e0fc", "#ffa557")):
                    key = (side, h, s)
                    if key in meshes:
                        x, f = meshes[key]
                        lines = plane_segments(nib.affines.apply_affine(inv, x), f, j, idx)
                        ax.add_collection(LineCollection(lines, colors=color, linewidths=0.7))
            ax.set_title(f"{title}   /   {name} {idx}", loc="left", color="white", fontsize=10)
            if maps and i == 0:
                mapname, delta = maps
                ax = axes[-1, j]
                ax.imshow(np.take(vox, idx, axis=j).T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
                diff = np.take(delta, idx, axis=j).T
                ax.imshow(np.ma.masked_where(~diff, diff), origin="lower", cmap="autumn",
                          vmin=1, vmax=2, interpolation="nearest", alpha=0.9)
                ax.set_title(f"{mapname}   /   label differences", loc="left", color="white", fontsize=10)
    for ax in axes.ravel():
        ax.set_axis_off()
    legend = "White surface (cyan)    Pial surface (orange)" if have_mesh else "No paired surface contours"
    if not matched:
        legend += "    Grids differ, independent views"
    fig.suptitle(legend, color="white", y=0.985, fontsize=13)
    fig.subplots_adjust(left=0.025, right=0.975, top=0.915, bottom=0.03, wspace=0.06, hspace=0.18)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=175, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate(roots, figure_path=None):
    tic = time.monotonic()
    paths = [f"mri/{m}.mgz" for m in SEG]
    for hemi in HEMIS:
        paths += [f"surf/{hemi}.{x}" for x in ("white", "pial", "area", "thickness")]
        paths += [f"label/{hemi}.{x}" for x in ("aparc.annot", "cortex.label")]
        paths.append(f"stats/{hemi}.aparc.stats")
    report = {
        "subjects": {s: p.name for s, p in roots.items()},
        "missing": {s: [x for x in paths if not (p/x).is_file()] for s, p in roots.items()},
        "errors": {}, "segmentations": {}, "surfaces": {}, "white_pial": {},
        "vertex_metrics": {},
        "definitions": {
            "grid": "equal shape and scanner RAS corner distances <= 0.001 mm, no interpolation",
            "dice": "mean over union of labels except zero; unilateral labels score zero",
            "distance": "all vertices to closed target triangles, float64 AABB, both directed samples pooled",
            "crossings": "float64 positive-length proper intersection, excludes tangencies and coplanarity",
            "regions": "DK34 by name per hemisphere, values [candidate, reference]; area MAPE over positive references",
            "scope": "offline diagnostic, no equivalence or completeness inference",
        },
    }
    orig = {s: nib.load(p/"mri/orig.mgz") for s, p in roots.items()}
    if any(len(img.shape) != 3 for img in orig.values()):
        raise ValueError("3D orig.mgz required")
    geo = report["orig"] = grid(*orig.values())
    matched = geo["same_grid"]
    tr = {s: img.affine @ np.linalg.inv(img.header.get_vox2ras_tkr()) for s, img in orig.items()}
    geo["surface_to_scanner_ras"] = {s: a.tolist() for s, a in tr.items()}
    if matched:
        aa, bb = [np.asarray(img.dataobj, dtype=np.float32) for img in orig.values()]
        geo["equal_voxels"] = bool(np.array_equal(aa, bb))
        geo["intensity_mae"] = float(np.mean(np.abs(aa-bb), dtype=np.float64))
        del aa, bb
    maps = None
    for m in SEG:
        rel = f"mri/{m}.mgz"
        if any(rel in miss for miss in report["missing"].values()):
            continue
        try:
            imgs = [nib.load(p/rel) for p in roots.values()]
            geom = grid(*imgs)
            item = report["segmentations"][m] = {"grid": geom}
            if matched and geom["same_grid"]:
                a, b = [read_labels(img) for img in imgs]
                item.update(dice(a, b))
                if figure_path and m in ("aparc+aseg", "aseg", "aseg.presurf", "synthseg.rca") and grid(imgs[1], orig["reference"])["same_grid"]:
                    orient = nib.orientations.io_orientation(imgs[1].affine)
                    maps = (m, nib.orientations.apply_orientation(a != b, orient))
                del a, b
            else:
                item["skipped"] = "grid mismatch"
        except Exception as exc:
            report["errors"][rel] = str(exc)
    surfaces = {}
    stats, derived = ({s: {} for s in SIDES} for _ in range(2))
    for hemi in HEMIS:
        for kind in SHAPES:
            rel = f"surf/{hemi}.{kind}"
            item = report["surfaces"][f"{hemi}.{kind}"] = {}
            for side, root in roots.items():
                if not (root/rel).is_file():
                    continue
                try:
                    x, f = get_surface(root/rel)
                    tree = index(x[f])
                    item[side] = mesh_summary(x, f, tree)
                    del tree
                    scanner = nib.affines.apply_affine(tr[side], x)
                    surfaces[side, hemi, kind] = (np.ascontiguousarray(scanner), f)
                    print(hemi, kind, side, "mesh checked", flush=True)
                except Exception as exc:
                    report["errors"][side+"/"+rel] = str(exc)
            if matched and all(s in item for s in SIDES):
                vals = []
                for src, dst in (SIDES, SIDES[::-1]):
                    x, f = surfaces[dst, hemi, kind]
                    tree = index(x[f])
                    d = distances(surfaces[src, hemi, kind][0], *tree[:3])
                    del tree
                    vals.append(d)
                    item[src+"_to_"+dst] = describe(d)
                item["pooled"] = describe(np.concatenate(vals))
                item["symmetric_mean_mm"] = float((vals[0].mean()+vals[1].mean())*0.5)
        for side, root in roots.items():
            key = side+"/"+hemi
            white, pial = (surfaces.get((side, hemi, s)) for s in SHAPES)
            if white and pial:
                # 在原始表面坐标系判断穿越，避免刚体变换的舍入误差。
                a, fa = get_surface(root/"surf"/f"{hemi}.white")
                b, fb = get_surface(root/"surf"/f"{hemi}.pial")
                tree = index(a[fa])
                count, i, j = crossings(*tree[:3], False, b[fb])
                report["white_pial"][key] = dict(same_faces=np.array_equal(fa, fb), pairs=count,
                                                 white_faces=int(i.sum()), pial_faces=int(j.sum()))
                del tree
            try:
                rows = read_stats(root, hemi)
                stats[side].update({hemi+"."+name: row for name, row in rows.items()})
            except Exception as exc:
                report["errors"][key+".aparc.stats"] = str(exc)
            try:
                rows, info = read_vertex_metrics(root, hemi, len(white[0]) if white else None)
                derived[side].update({hemi+"."+name: row for name, row in rows.items()})
                report["vertex_metrics"][key] = info
            except Exception as exc:
                report["errors"][key+".vertex_metrics"] = str(exc)
    if matched:
        report["aparc_stats"] = regions(stats)
        report["aparc_from_vertex_maps"] = regions(derived)
    else:
        report["errors"]["grid"] = "orig grids differ, paired metrics skipped"
    if figure_path:
        try:
            figure(figure_path, orig, surfaces, maps, matched)
            report["figure"] = figure_path.name
        except Exception as exc:
            report["errors"]["figure"] = str(exc)
    report["offline_evaluation_seconds"] = time.monotonic()-tic
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True, help="FNIT 被试目录")
    parser.add_argument("--reference", type=Path, required=True, help="同一原始 T1 的 FreeSurfer 被试目录")
    parser.add_argument("--output", type=Path, required=True, help="离线指标 JSON")
    parser.add_argument("--figure", type=Path, help="可选 PNG 切片和表面交线图")
    args = parser.parse_args()
    roots = {s: getattr(args, s).resolve() for s in SIDES}
    if roots["candidate"] == roots["reference"]:
        parser.error("candidate and reference must differ")
    for path in (args.output, args.figure):
        if path and any(path.resolve().is_relative_to(root) for root in roots.values()):
            parser.error("keep evaluation outputs outside both subject directories")
    report = evaluate(roots, args.figure)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print(json.dumps(dict(errors=report["errors"], seconds=report["offline_evaluation_seconds"])))
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
