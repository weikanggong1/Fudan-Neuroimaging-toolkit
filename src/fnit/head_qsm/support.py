"""Quantisation-aware support and paired nigral measures."""
import torch


def native_support(chi, fitted_brain, *, explicit=None, integer_uih=False):
    if chi.ndim != 3 or chi.shape != fitted_brain.shape or not chi.isfinite().all():
        raise ValueError("Invalid QSM volume or shape")
    nz = chi != 0
    if explicit is not None:
        if explicit.shape != chi.shape or not ((explicit == 0) | (explicit == 1)).all():
            raise ValueError("Coverage must be binary and aligned")
        valid = explicit.bool()
        method = "explicit"
    elif integer_uih:
        if (chi != chi.round()).any():
            raise ValueError("Expected integer UIH storage")
        k = torch.arange(-1, 2, device=chi.device)
        r = sum(c.abs() for c in torch.meshgrid(k, k, k, indexing="ij"))
        kernels = torch.stack([r == 1, r > 0]).float()[:, None]
        # Count original neighbours only so filled voxels never propagate.
        six, shell = torch.nn.functional.conv3d(nz.float()[None, None], kernels, padding=1)[0]
        valid = nz | (fitted_brain.bool() & (six > 5.5) & (shell > 23.5))
        method = "UIH integer ppb, fitted brain, 6/6 face and >=24/26 shell"
    else:
        valid = nz
        method = "nonzero fallback"
    if not valid.any():
        raise ValueError("Empty QSM coverage")
    return valid, dict(method=method, valid=int(valid.sum()), retained_zero=int((valid & ~nz).sum()),
                       excluded_nonzero=int((nz & ~valid).sum()))


def positive_sn(atlas, coverage, chi, t2, fit):
    """Select both measurements with the same positive CSF-relative mask."""
    if not all(t.shape == atlas.shape for t in (coverage, chi, t2, fit)):
        raise ValueError("Mismatched nigra grids")
    base = atlas.bool() & coverage.bool() & chi.isfinite()
    pos = base & (chi > 0)
    valid = fit.bool() & t2.isfinite() & (t2 > 0)
    def median(values):
        return float(values.double().quantile(.5)) if values.numel() >= 10 else None
    return pos, dict(covered=int(base.sum()), positive=int(pos.sum()),
                     paired_t2_count=int((pos & valid).sum()), t2_ms=median(t2[pos & valid]),
                     anatomical_ppb=median(chi[base]), anatomical_t2_ms=median(t2[atlas & valid]))
