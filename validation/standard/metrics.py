"""Scores for paired outputs. Never resample, truncate, or silently drop NaNs."""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment


def _matched(a, b):
    def unit(x):
        x = x.astype(np.float64)
        x -= x.mean(1, keepdims=True)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        if (n == 0).any():
            raise ValueError("constant component")
        return x/n
    correlation = np.clip(unit(a) @ unit(b).T, -1.0, 1.0)
    row, col = linear_sum_assignment(-abs(correlation))
    corr = correlation[row, col]
    return {"mean_abs_r": float(abs(corr).mean()), "min_abs_r": float(abs(corr).min()),
            "permutation": col.tolist(), "signed_r": corr.tolist(), "n": len(row)}


def _continuous(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    diff = abs(a-b)
    result = dict(n=int(a.size), unequal=int(np.count_nonzero(diff)),
                  mae=float(diff.mean()), rmse=float(np.sqrt(np.mean(diff**2))),
                  p99_abs=float(np.percentile(diff, 99)), max_abs=float(diff.max()))
    if a.std() and b.std():
        result["r"] = float(np.corrcoef(a, b)[0, 1])
    return result


def compare(left, right, kind, mask=None):
    if kind == "lta":
        from .robust import compare_lta
        return compare_lta(left, right)
    if kind == "gifti":
        a, b = (np.asarray(nib.load(p).agg_data()) for p in (left, right))
        kind = "image"
    elif kind in ("matrix", "topup_motion", "eddy_motion"):
        a, b = (np.loadtxt(p) for p in (left, right))
    elif kind == "atoms":
        a, b = (np.load(p, allow_pickle=False) for p in (left, right))
    else:
        x, y = (nib.load(Path(p)) for p in (left, right))
        if isinstance(x, nib.Cifti2Image) or isinstance(y, nib.Cifti2Image):
            if not (isinstance(x, nib.Cifti2Image) and isinstance(y, nib.Cifti2Image)
                    and x.ndim == y.ndim and all(x.header.get_axis(i) == y.header.get_axis(i)
                                                for i in range(x.ndim))):
                raise ValueError("CIFTI axes differ")
        elif not np.allclose(x.affine, y.affine, rtol=0, atol=1e-3):
            raise ValueError(f"affine mismatch {np.max(abs(x.affine-y.affine)):.5g}")
        a, b = (np.asanyarray(img.dataobj) for img in (x, y))
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"output shape mismatch {a.shape}, {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("nonfinite output")
    info = {"shape": list(a.shape), "dtype": [str(a.dtype), str(b.dtype)]}
    if kind in ("topup_motion", "eddy_motion"):
        columns = 6 if kind == "topup_motion" else 16
        if a.ndim != 2 or a.shape[1] != columns:
            raise ValueError(f"expected {columns} columns for {kind}")
        # Quadratic EDDY stores ten additional field coefficients, not motion.
        return {**info, "n": int(a.shape[0] * 6),
                "translation_mae_mm": float(abs(a[:, :3]-b[:, :3]).mean()),
                "rotation_mae_rad": float(abs(a[:, 3:6]-b[:, 3:6]).mean())}
    if mask is not None:
        region = nib.load(mask)
        if region.shape != a.shape[:3] or not np.allclose(region.affine, x.affine, atol=1e-3, rtol=0):
            raise ValueError("incorrect mask geometry")
        selected = np.asarray(region.dataobj) > 0
        if not selected.any():
            raise ValueError("empty mask")
        a, b = a[selected], b[selected]
    if kind in ("components", "atoms"):
        if kind == "components":
            a, b = (z.reshape(-1, z.shape[-1]).T for z in (a, b))
        return {**info, **_matched(a, b)}
    if kind in ("labels", "mask"):
        if kind == "mask":
            a, b = a > 0, b > 0
        if not ((a == np.rint(a)).all() and (b == np.rint(b)).all()):
            raise ValueError("noninteger segmentation")
        def counts(z):
            labels, sizes = np.unique(z, return_counts=True)
            return {int(label): int(size) for label, size in zip(labels, sizes) if label}
        left_size, right_size, overlap = counts(a), counts(b), counts(a[a == b])
        scores = {str(k): 2 * overlap.get(k, 0)/(left_size.get(k, 0)+right_size.get(k, 0))
                  for k in sorted(left_size.keys() | right_size.keys())}
        if not scores:
            raise ValueError("two empty segmentations")
        return {**info, "dice": float(np.mean(list(scores.values()))), "per_label": scores,
                "n": int(a.size), "unequal": int((a != b).sum())}
    if kind not in ("matrix", "image", "field"):
        raise ValueError(f"unknown metric {kind}")
    score = _continuous(a, b)
    if kind == "field":
        if a.shape[-1] != 3:
            raise ValueError("expected 3-vector field")
        distance = np.linalg.norm(a.astype(float)-b, axis=-1)
        score.update(mean_mm=float(distance.mean()), p99_mm=float(np.percentile(distance, 99)))
    if kind == "matrix" and a.ndim == 2 and a.shape[1] == 6:
        score.update(rotation_mae_rad=float(abs(a[:, :3]-b[:, :3]).mean()),
                     translation_mae_mm=float(abs(a[:, 3:]-b[:, 3:]).mean()))
    return {**info, **score}
