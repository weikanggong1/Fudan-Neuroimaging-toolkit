"""GPU ico7 的平滑、标准膨胀、沟深与离散和连续曲率图。

输入和输出按同一顶点顺序排列。除标量检查和 nibabel 序列化外，几何、
邻域、角度表、曲率和统计均在输入设备上计算。不启动 FreeSurfer。
"""
from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter

import nibabel as nib
import nibabel.freesurfer.io as fsio
import torch

from .curvature_stats_torch import curvature_derivatives_tensor
from .discrete_curvature_torch import _cross, _dot, _length, _principal_curvatures
from .inflate_torch import TorchInflationContext
from .place_surface_normals import TorchFaceNormalTopology
from .surface_roi_curvature_gpu import _principal_curvatures_tensor
from .surface_thickness_gpu import _normals


def _ordered_unique(candidates, n, width):
    """行内稳定保留首次出现位置。n 为无效哨兵，不截断超宽邻域。"""
    values, positions = torch.sort(candidates, dim=1, stable=True)
    take = values != n
    take[:, 1:] &= values[:, 1:] != values[:, :-1]
    degree = take.sum(1)
    if (degree > width).any():
        raise ValueError("adjacency exceeds the ico7 bound")
    slots = positions.masked_fill(~take, candidates.shape[1]).sort(1).values[:, :width]
    valid = slots < candidates.shape[1]
    return candidates.gather(1, slots.masked_fill(~valid, 0)).masked_fill(~valid, 0), degree, valid


class _Normals(TorchFaceNormalTopology):
    """为项目的有序单位法向内核提供 GPU 上的前后角点表。"""

    def __init__(self, previous, following, active):
        self.nvertices, self.max_degree = previous.shape
        self.device = previous.device
        self.previous = previous.T.contiguous()
        self.following = following.T.contiguous()
        self.active = active.T.contiguous()


class _Context(TorchInflationContext):
    """保留 FNIT 的膨胀积分、距离、弹簧、RMS 和收尾，替换 CPU 拓扑。"""

    def __init__(self, faces, n):
        self.nvertices, self.device, self.faces = n, faces.device, faces
        flat = faces.flatten()
        row, inc = flat.sort(stable=True)
        centers = torch.arange(n, device=self.device)
        offsets = torch.searchsorted(row, centers)
        degree = torch.diff(offsets, append=offsets.new_full((1,), len(row)))
        if ((degree < 5) | (degree > 6)).any() or (degree == 5).sum() != 12:
            raise ValueError("expected exactly twelve five-valent vertices and otherwise six")
        slots = torch.arange(6, device=self.device)[None, :]
        valid = slots < degree[:, None]
        angle = inc[offsets[:, None] + torch.where(valid, slots, 0)]
        self.ids, self.corner = angle // 3, angle % 3
        prev = faces[self.ids, (self.corner + 2) % 3]
        nxt = faces[self.ids, (self.corner + 1) % 3]
        self.normals = _Normals(prev, nxt, valid)

        # 在同一中心周围，每条有向边恰有一条反向边。复用离散曲率
        # 首面/首个相邻面优先规则，沿该方向绕一周，避免 CPU 角点 CSR。
        reverse = ((nxt[:, :, None] == prev[:, None, :])
                   & valid[:, :, None] & valid[:, None, :])
        if ((prev == nxt) | (prev == centers[:, None]) | (nxt == centers[:, None])).any():
            raise ValueError("triangle has repeated vertex")
        if not torch.equal(reverse.sum(1), valid.long()) or not torch.equal(reverse.sum(2), valid.long()):
            raise ValueError("boundary, nonmanifold edge or inconsistent winding")
        forward = reverse.int().argmax(2)
        backward = reverse.int().argmax(1)
        go_forward = (forward[:, 0] < backward[:, 0])[:, None]
        shift = torch.where(go_forward, forward, backward)
        steps = [torch.zeros_like(degree)]
        for _ in range(5):
            steps.append(shift.gather(1, steps[-1][:, None]).squeeze(1))
        ring = torch.stack(steps, 1)
        if not torch.equal(ring.masked_fill(~valid, 6).sort(1).values, slots.masked_fill(~valid, 6)):
            raise ValueError("disconnected vertex link")
        self.ring = ring
        self.next_ring = shift.gather(1, ring)
        self.shared = torch.where(go_forward, nxt, prev)
        self.outer = torch.where(go_forward, prev, nxt)

        # 原面序，每个角点先前后邻点，再按一环先后顺序扩展完整二环。
        candidates = torch.stack((prev, nxt), 2).masked_fill(~valid[:, :, None], n).flatten(1)
        self.one, self.one_degree, self.one_valid = _ordered_unique(candidates, n, 6)
        if not torch.equal(degree, self.one_degree):
            raise ValueError("incomplete one-ring")
        adjacent = self.one[self.one]
        keep = self.one_valid[self.one] & self.one_valid[:, :, None] & (adjacent != centers[:, None, None])
        second = torch.cat((self.one.masked_fill(~valid, n), adjacent.masked_fill(~keep, n).flatten(1)), 1)
        self.two, self.two_degree, self.two_valid = _ordered_unique(second, n, 18)
        self.inverse_average_degree = self.two_degree.double().mean().float().reciprocal()
        self.count = (degree + 1).float()[:, None]
        self.inverse = self.count.reciprocal()

    def average(self, gradient, iterations, *, positions=False):
        """沿原邻点次序做 Jacobi 更新。平滑使用除法，梯度使用倒数乘法。"""
        current = gradient
        for _ in range(iterations):
            updated = current
            samples = current[self.one].masked_fill(~self.one_valid[:, :, None], 0)
            for sample in samples.unbind(1):
                updated = updated + sample
            current = updated / self.count if positions else updated * self.inverse
        return current

    def discrete(self, xyz):
        """smoothwm 离散面积角亏、符号二面角及项目的八图公式。"""
        tri = xyz[self.faces]
        cross = _cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = _length(cross)
        if (length < 1e-7).any():
            raise ValueError("near-degenerate smoothwm face")
        normal = cross * length.reciprocal()[:, None]
        # FNIT 的 100001 项 atan 表改为在输入设备上生成。角度按原
        # FP32 比值截断查表；采用双精度 atan 后舍入为 FP32。
        table = (torch.arange(100001, device=self.device, dtype=torch.float64) / 100000).atan().float()
        pi = xyz.new_full((), math.pi).double()
        face_angles = []
        for corner in range(3):
            origin = tri[:, corner]
            a = tri[:, (corner + 2) % 3] - origin
            b = tri[:, (corner + 1) % 3] - origin
            y, x = _dot(_cross(b, a), normal), _dot(a, b)
            ax, ay = x.abs(), y.abs()
            low, high = torch.minimum(ax, ay), torch.maximum(ax, ay)
            index = torch.where(high == 0, 0, (100000 * low / high).long()).clamp_(0, 100000)
            value = table[index]
            value = torch.where(ax >= ay, value, math.pi / 2 - value).double()
            value = torch.where(x < 0, pi - value, value)
            face_angles.append(torch.where(y < 0, -value, value).float())
        angles = torch.stack(face_angles, 1)

        ids = self.ids.gather(1, self.ring)
        corners = self.corner.gather(1, self.ring)
        ni, nj = normal[ids], normal[self.ids.gather(1, self.next_ring)]
        cosine = (_dot(ni, nj) / (_length(ni) * _length(nj))).clamp_(-1, 1)
        outer = xyz[self.outer.gather(1, self.ring)]
        inner = xyz[self.shared.gather(1, self.next_ring)]
        plus = _length((outer + ni) - (inner + nj))
        minus = _length((outer - ni) - (inner - nj))
        signed = torch.acos(cosine) * torch.where(plus < minus, 1, -1)
        edge = _length(xyz[self.shared.gather(1, self.ring)] - xyz[:, None, :])

        def ordered_sum(values):
            columns = values.masked_fill(~self.one_valid, 0).unbind(1)
            return sum(columns[1:], columns[0])

        area_sum = ordered_sum((length * .5)[ids])
        angle_sum = ordered_sum(angles[ids, corners])
        normal_sum = ordered_sum(signed * edge)
        gaussian = ((xyz.new_full((), 3.) / area_sum).double() * (2 * math.pi - angle_sum.double())).float()
        mean = (.75 / area_sum.double() * normal_sum.double()).float()
        k1, k2, negative = _principal_curvatures(mean, gaussian, False)
        return {"K": gaussian, "H": mean, "K1": k1, "K2": k2,
                **curvature_derivatives_tensor(k1, k2)}, int(negative.sum())

    def continuous(self, xyz):
        """inflated.H/K 使用 FNIT 的两跳二次曲面拟合及原有 SVD 截断。"""
        neighbors = self.two.masked_fill(~self.two_valid, self.nvertices).sort(1).values
        mask = neighbors != self.nvertices
        k = _principal_curvatures_tensor(xyz, _normals(xyz, self.faces), neighbors.masked_fill(~mask, 0), mask)
        return {"H": (k[:, 0] + k[:, 1]) * .5, "K": k[:, 0] * k[:, 1]}


def _quality(xyz, faces):
    a, b, c = xyz[faces].unbind(1)
    cross = _cross(b-a, c-a)
    area = _length(cross) * .5
    if not torch.isfinite(area).all() or (area == 0).any():
        raise ValueError("nonfinite or zero-area triangle")
    return {"area_mm2": float(area.sum(dtype=torch.float64)),
            "minimum_face_mm2": float(area.min()),
            "signed_volume_mm3": float(_dot(a, cross).sum(dtype=torch.float64)/6)}


@torch.inference_mode()
def folding(white, faces, root, hemi):
    """单侧 CUDA FP32 white[163842,3]、int64 faces[327680,3] → 13 个 surf 文件。

    white 是有序 ico7 的 tkReg RAS 坐标，单位 mm。faces 为同设备闭合有向
    三角面，root 为被试目录，hemi 为 lh 或 rh。返回可直接写 JSON 的耗时、
    方法与质量记录。失败直接抛出，未检查自相交或与参考的数值一致性。
    """
    if hemi not in ("lh", "rh") or white.shape != (163842, 3) or faces.shape != (327680, 3):
        raise ValueError("expected lh/rh ico7 surface")
    if not white.is_cuda or white.device != faces.device or white.dtype != torch.float32 or faces.dtype != torch.long:
        raise ValueError("expected CUDA float32 coordinates and int64 faces on the same GPU")
    device = white.device

    def now():
        torch.cuda.synchronize(device)
        return perf_counter()

    started = now()
    if not torch.isfinite(white).all() or (faces < 0).any() or (faces >= len(white)).any():
        raise ValueError("invalid coordinates or vertex indices")
    with torch.autocast("cuda", enabled=False):
        ctx = _Context(faces, len(white))
        smooth = ctx.average(white, 3, positions=True)
        after_smooth = now()
        state = ctx.integrate(vertices=smooth, niterations=10, rms_target=.015)
        inflated, sulc = ctx.finalize(coordinates=state["coordinates"], original_vertices=smooth, sulc=state["sulc"])
        after_inflate = now()
        discrete, negative = ctx.discrete(smooth)
        continuous = ctx.continuous(inflated)
        maps = {"sulc": sulc, **{f"smoothwm.{k}.crv": v for k, v in discrete.items()},
                **{f"inflated.{k}": v for k, v in continuous.items()}}
        if not torch.isfinite(torch.stack(tuple(maps.values()))).all():
            raise FloatingPointError("nonfinite folding maps")
        quality = {k: _quality(x, faces) for k, x in
                   (("white", white), ("smoothwm", smooth), ("inflated", inflated))}
        quality["sulc_mm"] = {"mean": float(sulc.double().mean()), "std": float(sulc.std(correction=0)),
                              "min": float(sulc.min()), "max": float(sulc.max())}
        quality["negative_H2_minus_K_vertices"] = negative
        quality["self_intersections"] = "not_assessed"
        quality["euler"] = len(white) - len(faces)*3//2 + len(faces)
        after_curv = now()
    dest = Path(root) / "surf"
    dest.mkdir(exist_ok=True, parents=True)
    host_faces = faces.int().cpu().numpy()
    # 与 white、pial 使用同一份 orig 头信息。只读取 header，不读取体数据。
    source = Path(root) / "mri/orig.mgz"
    info = None
    if source.is_file():
        header = nib.load(source).header
        info = dict(head=[2, 0, 20], valid="1", filename="orig.mgz",
                    volume=header["dims"][:3], voxelsize=header["delta"],
                    xras=header["Mdc"][0], yras=header["Mdc"][1],
                    zras=header["Mdc"][2], cras=header["Pxyz_c"])
    for name, array in (("smoothwm", smooth), ("inflated", inflated)):
        fsio.write_geometry(str(dest/f"{hemi}.{name}"), array.cpu().numpy(), host_faces,
                            create_stamp="created by FNIT ico7 CUDA", volume_info=info)
    for name, array in maps.items():
        fsio.write_morph_data(str(dest/f"{hemi}.{name}"), array.cpu().numpy(), fnum=len(faces))
    end = now()
    return {"hemi": hemi, "device": str(device), "has_volume_info": info is not None,
            "outputs": [f"surf/{hemi}.{name}" for name in
            ("smoothwm", "inflated", *maps)], "quality": quality,
            "smoothwm": "three ordered one-ring passes on final predicted white instead of white.preaparc",
            "inflation": {"algorithm": "FNIT TorchInflationContext, full ordered two-ring; area rescaling",
                          "gradient_averages": [16, 8, 4, 2, 1, 0], "iterations_per_scale": 10,
                          "steps": state["steps"], "rms_target": .015, "final_rms": state["final_rms"],
                          "stopped_by_rms": state["stopped_by_rms"],
                          "sulc": "mean-centered accumulated normal displacement"},
            "curvature": {"smoothwm": "discrete angular defect and signed dihedral, GPU atan lookup",
                          "inflated": "continuous FNIT two-hop quadric SVD fit, sorted neighbor indices",
                          "reference_equivalence": "not_assessed"},
            "seconds": {"topology_and_smoothing": after_smooth-started, "inflation": after_inflate-after_smooth,
                        "curvature_and_qa": after_curv-after_inflate, "write": end-after_curv,
                        "total": end-started}}
