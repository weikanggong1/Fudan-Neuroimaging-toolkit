"""Six degree-of-freedom TOF registration and independent candidate scoring."""
import nibabel as nb
import numpy as np
import torch
from torch.nn import functional as F

from fnit.flirt.core import TorchFLIRT
from fnit._world_resampling import resample_world_image
from asl_registration import _header, _world, _ncc
from gre_regions import axes


def _initial(moving, target):
    transform = _header(moving, target)
    rot = transform[:3, :3].copy()
    u, scales, vh = np.linalg.svd(rot)
    orthogonal = u @ vh
    if np.linalg.det(orthogonal) <= 0 or np.max(np.abs(scales-1)) >= .025:
        raise ValueError("TOF/T1 header geometry does not admit a rigid initialisation")
    centre = nb.affines.apply_affine(axes(moving), (np.array(moving.shape)-1)*.5)
    transform[:3, 3] += (rot-orthogonal) @ centre
    transform[:3, :3] = orthogonal
    return transform


def _filter(x, axis, sigma, derivative=False):
    """Gaussian or first derivative. Reflect about the outer faces of the image."""
    r = int(4*sigma+.5)
    if not r:
        return x
    d = torch.arange(-r, r+1, device=x.device, dtype=torch.float64)
    kernel = torch.exp(-.5*(d/sigma)**2)
    kernel /= kernel.sum()
    if derivative:
        kernel *= d / sigma**2
    n = x.size(axis)
    ids = torch.arange(-r, n+r, device=x.device) % (2*n)
    data = x.movedim(axis, -1).index_select(-1, torch.minimum(ids, 2*n-1-ids))
    result = torch.zeros(data.shape[:-1]+(n,), device=x.device, dtype=torch.float64)
    for i, coefficient in enumerate(kernel.tolist()):
        result.add_(data[..., i:i+n], alpha=coefficient)
    return result.float().movedim(-1, axis)


def _gradient(x):
    magnitude = torch.zeros_like(x)
    for direction in range(3):
        part = x
        for axis in range(3):
            part = _filter(part, axis, .9, axis==direction)
        magnitude.addcmul_(part, part)
    return magnitude.sqrt_()


def _nmi(x, y):
    """48-bin MI normalised by the geometric mean of marginal entropies."""
    def ids(v):
        a = v[::max(1,v.numel()//250000)].double()
        low, high = torch.quantile(a, a.new_tensor([.005,.995]))
        if high <= low:
            raise ValueError("Insufficient TOF overlap contrast")
        return ((a-low) * (48/(high-low))).long().clamp_(0,47)
    counts = torch.bincount(48*ids(x)+ids(y), minlength=48**2).double().view(48,48)
    p = counts / counts.sum()
    def entropy(w):
        return -torch.special.xlogy(w,w).sum()
    hx, hy = entropy(p.sum(0)), entropy(p.sum(1))
    if min(float(hx),float(hy)) <= 0:
        raise ValueError("Zero marginal entropy")
    return float((hx+hy-entropy(p))/torch.sqrt(hx*hy))


def _inner(volume):
    """Two iterations of six-connected erosion."""
    for _ in range(2):
        x = F.pad(volume, (1,)*6, value=False)
        new = volume.clone()
        for axis in range(3):
            for side in (0,2):
                sl = [slice(1,-1)]*3
                sl[axis] = slice(side,side+volume.shape[axis])
                new.logical_and_(x[tuple(sl)])
        volume = new
    return volume


@torch.inference_mode()
def register(mov, ref, mask, device="cuda:0"):
    steps = np.maximum(1, np.rint(1 / np.array(mov.header.get_zooms()[:3])).astype(int))
    raw = mov.get_fdata(dtype=np.float32)
    if not np.isfinite(raw).all() or np.ptp(raw)==0:
        raise ValueError("Invalid TOF intensities")
    low = torch.as_tensor(np.ascontiguousarray(raw), device=device)
    for axis, step in enumerate(steps):
        if step > 1:
            low = _filter(low, axis, .43*step)
    data = low[tuple(slice(None,None,int(n)) for n in steps)].contiguous().cpu().numpy()
    reduced = nb.Nifti1Image(data, mov.affine @ np.diag([*steps,1.]))
    del low
    initial = _initial(reduced, ref)
    fitter = TorchFLIRT(dof=6, cost="normmi", angular_search=False, device=device,
                        execution="cuda_fast", memory_budget_gb=5)
    fitted = fitter(reduced, ref, init=initial, refweight=mask).matrix
    brain = torch.as_tensor(np.asarray(mask.dataobj)>0, device=device)
    fixed = torch.as_tensor(ref.get_fdata(dtype=np.float32), device=device)
    gradient = _gradient(fixed)
    centre = nb.affines.apply_affine(axes(ref), (np.asarray(ref.shape)-1)*.5)

    def evaluate(mat):
        inverse = np.linalg.inv(_world(mat, reduced, ref))
        view = resample_world_image(reduced, ref, inverse, device=device)
        values = torch.as_tensor(np.asarray(view.dataobj), device=device)
        # Exclude extrapolated partial voxels, as in constant-mode affine sampling.
        ones = nb.Nifti1Image(np.ones(reduced.shape,np.float32),reduced.affine)
        support = resample_world_image(ones, ref, inverse, device=device)
        values = torch.where(torch.as_tensor(np.asarray(support.dataobj),device=device)>=.99999, values, 0)
        common = brain & (values>0)
        if int(common.sum()) <= 1024:
            raise ValueError("Insufficient T1/TOF registration support")
        reduction = mat @ np.linalg.inv(initial)
        rotation = reduction[:3,:3]
        shift = float(np.linalg.norm(nb.affines.apply_affine(reduction,centre)-centre))
        angle = float(np.degrees(np.arccos(np.clip((rotation.trace()-1)*.5,-1,1))))
        fraction = float(common.sum().double()/brain.sum())
        mi = _nmi(fixed[common], values[common])
        corr = _ncc(gradient, _gradient(values), _inner(common))
        if not np.isfinite([shift,angle,mi,corr]).all():
            raise ValueError("Non-finite TOF registration QC")
        ok = (shift<=25 and angle<=18 and fraction>.12 and mi>.012 and corr>.01 and
              np.linalg.det(rotation)>0 and np.allclose(rotation.T@rotation,np.eye(3),atol=.002))
        return dict(acceptable=bool(ok), shift_mm=shift, rotation_deg=angle, brain_coverage=fraction,
                    nmi=mi, gradient_correlation=corr)

    candidates = {"geometry":initial, "rigid":fitted}
    reports = {}
    for key, mat in candidates.items():
        try:
            reports[key] = evaluate(mat)
        except (ValueError, np.linalg.LinAlgError) as exc:
            reports[key] = dict(acceptable=False, error=str(exc))
    allowed = [name for name, item in reports.items() if item["acceptable"]]
    if not allowed:
        raise ValueError(f"Check TOF registration: {reports}")
    selected = max(allowed, key=lambda k:reports[k]["nmi"]+.1*reports[k]["gradient_correlation"])
    matrix = candidates[selected] @ np.linalg.inv(initial) @ _initial(mov,ref)
    world = _world(matrix, mov, ref)
    vox = np.linalg.inv(ref.affine) @ world @ mov.affine
    return matrix, world, dict(selected=selected, candidates=reports, stride=steps.tolist(),
                               voxel_to_t1_voxel=vox.tolist())


def brain_support(mask):
    """Fill enclosed cavities and close the skull base with physical 4/3 mm radii."""
    from anat_extended import squared_edt
    from scipy.ndimage import binary_fill_holes
    mm = mask.header.get_zooms()[:3]
    full = torch.as_tensor(binary_fill_holes(np.asarray(mask.dataobj)>0), device="cuda:0")
    expanded = squared_edt(full,mm) <= 16.
    closed = squared_edt(~expanded,mm) > 9.
    return nb.Nifti1Image(binary_fill_holes(closed.cpu().numpy()).astype(np.uint8),mask.affine)

