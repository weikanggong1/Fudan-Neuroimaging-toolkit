"""HEAD T1 inverse, including out-of-grid samples and two-way error checks."""
import numpy as np
import torch
import torch.nn.functional as F
from fnit.applywarp.core import _fsl_voxel_matrix, _spatial_grid, FSL_FNIRT_DISPLACEMENT_FIELD
from fnit.convertwarp.core import WarpFieldResult, _field_image


def _sampler(field, axes):
    # Positions are scaled mm. Reverse tensor storage once so the last dimension is X.
    source = field.permute(3, 2, 1, 0).contiguous().double()[None]
    extents = field.new_tensor(field.shape[:3], dtype=torch.float64) - 1
    step = torch.as_tensor(np.diag(axes)[:3].copy(), device=field.device)
    scale = 2 / (extents * step)
    offset = -1 - scale * torch.as_tensor(axes[:3, 3], device=field.device)

    def sample(points):
        grid = points * scale + offset
        result = F.grid_sample(source, grid[None, None, None], mode="bilinear",
                               padding_mode="border", align_corners=True)
        return result[0, :, 0, 0].T.float()
    return sample


def _quantiles(residual):
    return torch.quantile(residual, residual.new_tensor([.50, .95, .99, 1.])).tolist()


@torch.no_grad()
def invert_t1(native, forward, linear, extract, *, device="cuda:0"):
    """Invert a relative 1 mm MNI field. linear maps native to MNI in scaled mm."""
    axes = _fsl_voxel_matrix(forward)
    if (forward.shape != extract.shape + (3,) or len(native.shape) != 3
            or not np.allclose(forward.affine, extract.affine, rtol=0, atol=.001)
            or not np.allclose(axes, np.eye(4), rtol=0, atol=.0001)):
        raise ValueError("Expected a 1 mm radiological template and a matching mask")
    def tensor(image):
        return torch.as_tensor(np.ascontiguousarray(image.dataobj, dtype=np.float32), device=device)
    field = tensor(forward)
    transform = torch.as_tensor(linear, dtype=torch.float64, device=device)
    if (not field.isfinite().all() or transform.shape != (4, 4) or not transform.isfinite().all()
            or not torch.linalg.det(transform[:3, :3]) > 0):
        raise ValueError("Invalid T1 registration")
    native_axes = _fsl_voxel_matrix(native)
    points = _spatial_grid(native.shape, native_axes, torch.device(device)).reshape(3, -1).T.contiguous()
    current = points @ transform[:3, :3].T + transform[:3, 3]
    sample = _sampler(field, axes)
    tol = .0005
    # Retire individual points after the final damped update. Outside the MNI field
    # the displacement, not the mapped position, is held at its nearest boundary.
    pending = torch.arange(len(points), device=device)
    for step in range(40):
        y = current[pending]
        delta = points[pending] - y - sample(y)
        current[pending] = y.add_(delta, alpha=.87)
        pending = pending[delta.abs().amax(dim=1) > tol]
        if not pending.numel():
            break
    error = torch.linalg.vector_norm(current - points + sample(current), dim=1)
    inv = (current - points).float().reshape(*native.shape, 3)
    if not inv.isfinite().all():
        raise ValueError("Invalid inverse T1 field")
    mask = tensor(extract) > .5
    standard = mask.nonzero().double()
    native_mm = standard + field[mask]
    matrix = torch.as_tensor(np.linalg.inv(native_axes), device=device)
    vox = native_mm @ matrix[:3, :3].T + matrix[:3, 3]
    inside = ((vox >= 0) & (vox <= vox.new_tensor(native.shape)-1)).all(dim=1)
    fraction = float(inside.double().mean())
    if not fraction > .95:
        raise ValueError("Insufficient MNI brain coverage in the native T1 grid")
    brain_mm = native_mm[inside]
    residual = torch.linalg.vector_norm(brain_mm + _sampler(inv, native_axes)(brain_mm)
                                        - standard[inside], dim=1)
    qc = dict(device=str(device), matrix_coordinates="FSL scaled-mm", input_convention="relative",
              output_convention="relative", iterations=40, iterations_used=step+1,
              tolerance_mm=tol, relaxation=.87, converged=not pending.numel(),
              pending=int(pending.numel()), in_FOV=fraction, template_brain_voxels=len(inside),
              in_bounds_voxels=len(residual), MNI_brain_roundtrip_mm=_quantiles(residual),
              native_grid_roundtrip_mm=_quantiles(error))
    if not (qc["MNI_brain_roundtrip_mm"][2] < .6 and qc["native_grid_roundtrip_mm"][2] < .1):
        raise ValueError(f"T1 inversion failed round-trip QC: {qc}")
    image = _field_image(native, inv.movedim(-1, 0), copy_data=False,
                         intent_code=FSL_FNIRT_DISPLACEMENT_FIELD)
    valid = ((current >= 0) & (current <= current.new_tensor(extract.shape)-1)).all(dim=1)
    return WarpFieldResult(image, float(valid.double().mean()), qc)

