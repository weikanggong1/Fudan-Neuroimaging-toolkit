"""Assign FNIT white matter labels by exact 5-mm inward vertex search."""
import torch
import triton
import triton.language as tl

from .surface_thickness_gpu import _normals


@triton.jit
def _inward_vertex(P, XYZ, NORMAL, VERTEX, BEGIN, END, NEAREST,
                   RADIUS2, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x, y, z = tl.load(P+3*row), tl.load(P+3*row+1), tl.load(P+3*row+2)
    begin = tl.load(BEGIN+row)
    end = tl.load(END+row)
    best = tl.full([BLOCK], float("inf"), tl.float32)
    found = tl.full([BLOCK], 2147483647, tl.int32)
    # The x slab is a complete superset of the allowed distance ball.
    for first in range(begin, end, BLOCK):
        q = first + tl.arange(0, BLOCK)
        ok = q < end
        dx = x - tl.load(XYZ+3*q, ok, 0.)
        dy = y - tl.load(XYZ+3*q+1, ok, 0.)
        dz = z - tl.load(XYZ+3*q+2, ok, 0.)
        dist = dx*dx + dy*dy + dz*dz
        nx = tl.load(NORMAL+3*q, ok, 0.)
        ny = tl.load(NORMAL+3*q+1, ok, 0.)
        nz = tl.load(NORMAL+3*q+2, ok, 0.)
        key = tl.load(VERTEX+q, ok, 0)
        valid = ok & (dist <= RADIUS2) & (nx*dx + ny*dy + nz*dz <= 0.)
        update = valid & ((dist < best) | ((dist == best) & (key < found)))
        best = tl.where(update, dist, best)
        found = tl.where(update, key, found)
    minimum = tl.min(best, 0)
    index = tl.min(tl.where(best == minimum, found, 2147483647), 0)
    tl.store(NEAREST + row, tl.where(minimum <= RADIUS2, index, -1))


def closest(tkr, xyz, normal=None, cortex=None, *, max_mm=None):
    """Exact query by widening a sorted x slab until the distance bound holds."""
    if cortex is None:
        cortex = torch.arange(len(xyz), device=xyz.device)
    ids = cortex[xyz[cortex, 0].argsort()]
    if not len(ids):
        raise ValueError("empty cortical search domain")
    surface = xyz[ids].contiguous()
    normals = normal[ids].contiguous() if normal is not None else torch.zeros_like(surface)
    axis = surface[:, 0].contiguous()
    distance = tkr.new_full((len(tkr),), torch.inf)
    vertices = ids.new_full((len(tkr),), -1)
    pending = torch.arange(len(tkr), device=tkr.device)
    for radius in ([max_mm] if max_mm else [4., 12., 32., 1024.]):
        if not len(pending):
            break
        pts = tkr[pending].contiguous()
        low = torch.searchsorted(axis, pts[:, 0] - radius, out_int32=True)
        high = torch.searchsorted(axis, pts[:, 0] + radius, right=True, out_int32=True)
        indices = torch.empty(len(pts), dtype=torch.int32, device=pts.device)
        with torch.cuda.device(pts.device):
            _inward_vertex[(len(pts),)](pts, surface, normals, ids.int(), low, high,
                                        indices, float(radius ** 2), 512, num_warps=4)
        ok = indices >= 0
        matched = pending[ok]
        vertices[matched] = indices[ok].long()
        distance[matched] = (tkr[matched] - xyz[vertices[matched]]).square().sum(1)
        pending = pending[~ok]
    return distance, vertices


def voxel_tkr(points):
    return torch.stack((128 - points[:, 0], points[:, 2] - 128, 128 - points[:, 1]), 1).float()


def side_faces(faces, side):
    """Accept the existing shared [F,3] tensor or two independent [F_h,3] tensors."""
    if not isinstance(faces, (tuple, list)):
        return faces
    if len(faces) != 2:
        raise ValueError("expected shared faces or a pair of face tensors")
    return faces[side]


def label_wm(aparc, white, faces, annotations, *, cortex_masks=None):
    """Return int32 wmparc on a unit LIA grid. Surface coordinates use tkReg RAS."""
    output = aparc.clone()
    # Match FNIT's independent surf2volseg WM rule for hypointensities.
    # tkReg RAS x is 128 - voxel_i on the conformed grid. Midline ties go left.
    side = torch.arange(256, device=aparc.device)[:, None, None] >= 128
    output[(aparc >= 87) & (aparc <= 89) & side] = 5001
    output[(aparc >= 87) & (aparc <= 89) & ~side] = 5002
    for i, wm in enumerate((2, 41)):
        eligible = (aparc == wm) | (aparc == 78+i) | ((aparc == 77) & (side if i == 0 else ~side))
        points = torch.nonzero(eligible)
        xyz = white[i]
        annotation = annotations[i]
        eligible_vertices = annotation > 0 if cortex_masks is None else cortex_masks[i]
        _, indices = closest(voxel_tkr(points), xyz, _normals(xyz, side_faces(faces, i)),
                             torch.where(eligible_vertices)[0], max_mm=5.)
        value = torch.where((indices >= 0) & (annotation[indices] > 0), 3000 + 1000*i + annotation[indices], 5001+i)
        output[tuple(points.T)] = value.int()
    return output
