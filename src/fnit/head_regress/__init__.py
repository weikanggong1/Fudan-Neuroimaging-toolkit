"""One joint, mean-preserving nuisance projection before spatial mapping."""
from pathlib import Path
import hashlib
import io
import json
import numpy as np

_MOTION = ("rot_x", "rot_y", "rot_z", "trans_x", "trans_y", "trans_z")
COLUMNS = ("white_matter", "csf") + _MOTION + tuple("d_" + k for k in _MOTION)
MODEL = "WM_CSF_12motion"
THRESHOLD = 0.90


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _motion12(motion, nt):
    m = _array(motion).astype(np.float64)
    if m.shape != (nt, 6) or not np.isfinite(m).all():
        raise ValueError("Expected one finite row of six rigid parameters per volume")
    try:
        from fnit.fmri.confounds import motion_regressors
    except ModuleNotFoundError as exc:
        # The standalone reference installation does not require PyTorch.
        if exc.name not in ("fnit.fmri", "fnit.fmri.confounds", "torch"):
            raise
        return np.column_stack((m, np.diff(m, axis=0, prepend=m[:1])))
    return motion_regressors(m, model=12)


def _basis(design, nt):
    d = _array(design).astype(np.float64)
    if d.shape != (nt, len(COLUMNS)) or not np.isfinite(d).all():
        raise ValueError("Expected a finite T by 14 nuisance design")
    x = d[:, np.ptp(d, axis=0) > 0]
    if not x.shape[1]:
        raise ValueError("No varying nuisance signals")
    x -= x.mean(axis=0)
    x /= np.linalg.norm(x, axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    q = u[:, s > max(x.shape) * np.finfo(float).eps * s[0]]
    if q.shape[1] + 1 >= nt:
        raise ValueError("No residual degrees of freedom")
    return q


def _active(data, mask):
    if not 2 <= data.ndim <= 4 or data.shape[-1] < 3:
        raise ValueError("Expected time on the last axis")
    if mask is None:
        return np.ones(data.shape[:-1], dtype=bool)
    m = _array(mask)
    if m.shape != data.shape[:-1] or not np.isfinite(m).all():
        raise ValueError("Invalid or mismatched BOLD analysis mask")
    if not np.any(m > 0):
        raise ValueError("Empty BOLD analysis mask")
    return m > 0


def _project(data, active, q):
    nt = data.shape[-1]
    gpu = hasattr(data, "detach")
    if gpu:
        import torch
        src = data.detach().reshape(-1, nt)
        out = torch.zeros(src.shape, device=src.device, dtype=torch.float32)
        q = torch.as_tensor(q.copy(), dtype=torch.float64, device=src.device)
    else:
        src = np.asarray(data).reshape(-1, nt)
        out = np.zeros(src.shape, dtype=np.float32)
    index = np.flatnonzero(active)
    for begin in range(0, len(index), 16384):
        idx = index[begin:begin + 16384]
        if gpu:
            idx = torch.as_tensor(idx, device=src.device)
            y = src.index_select(0, idx).double()
            if not torch.isfinite(y).all():
                raise ValueError("Nonfinite BOLD inside the analysis mask")
            residual = y - y.mean(dim=1, keepdim=True)
            out.index_copy_(0, idx, (y - (residual @ q) @ q.T).float())
        else:
            y = src[idx].astype(np.float64)
            if not np.isfinite(y).all():
                raise ValueError("Nonfinite BOLD inside the analysis mask")
            residual = y - y.mean(axis=1, keepdims=True)
            out[idx] = y - (residual @ q) @ q.T
    return out.reshape(data.shape)


def apply_design(data, mask, design):
    """Apply a known T by 14 design, with the original per-voxel mean restored."""
    active = _active(data, mask)
    return _project(data, active, _basis(design, data.shape[-1]))


def regress(data, mask, wm_pve, csf_pve, motion):
    """Return clean float32 data, the uncentered design, and JSON-safe metadata.

    Input may be a NumPy array or a tensor. All spatial inputs must already
    share the BOLD grid. A masked V by T matrix accepts a None brain mask.
    """
    active = _active(data, mask)
    nt = data.shape[-1]
    wm, csf = map(_array, (wm_pve, csf_pve))
    for p in (wm, csf):
        if p.shape != active.shape or not np.isfinite(p[active]).all():
            raise ValueError("Invalid or mismatched BOLD-space tissue map")
        if np.any((p[active] < -1e-4) | (p[active] > 1.0001)):
            raise ValueError("Expected tissue probabilities in [0, 1]")
    selected = (active & (wm >= THRESHOLD) & (csf < THRESHOLD),
                active & (csf >= THRESHOLD) & (wm < THRESHOLD))
    columns = []
    for name, keep in zip(COLUMNS, selected):
        if not keep.any():
            raise ValueError("Empty high-probability tissue mask: " + name)
        if hasattr(data, "detach"):
            import torch
            idx = torch.as_tensor(np.flatnonzero(keep), device=data.device)
            series = data.detach().reshape(-1, nt).index_select(0, idx)
            mean = _array(series.mean(dim=0, dtype=torch.float64))
        else:
            mean = data[keep].mean(axis=0, dtype=np.float64)
        if not np.isfinite(mean).all() or np.ptp(mean) == 0:
            raise ValueError("Invalid or constant tissue time course: " + name)
        columns.append(mean)
    design = np.column_stack((*columns, _motion12(motion, nt)))
    q = _basis(design, nt)
    clean = _project(data, active, q)
    qc = dict(model=MODEL, version=1, columns=list(COLUMNS), n_volumes=int(nt),
              wm_voxels=int(selected[0].sum()), csf_voxels=int(selected[1].sum()),
              brain_voxels=int(active.sum()), threshold=THRESHOLD,
              motion_units=["rad"] * 3 + ["mm"] * 3,
              difference="current minus previous, first row zero",
              mean_preserved=True, intercept=True, global_signal=False,
              nuisance_rank=int(q.shape[1]), residual_dof=int(nt - q.shape[1] - 1),
              method="joint centered SVD projection, voxel mean restored")
    return clean, design, qc


def save_design(folder, design, qc):
    """Write the exact regressors and provenance without changing motion/DVARS logs."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    s = io.StringIO()
    np.savetxt(s, design, fmt="%.17g", delimiter="\t", header="\t".join(COLUMNS), comments="")
    raw = s.getvalue().encode("ascii")
    qc["design_sha256"] = hashlib.sha256(raw).hexdigest()
    info = json.dumps(qc, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    (folder / "nuisance.tsv").write_bytes(raw)
    (folder / "nuisance.json").write_text(info, encoding="utf-8")
