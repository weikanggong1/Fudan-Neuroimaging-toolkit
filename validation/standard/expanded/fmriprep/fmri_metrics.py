"""Metrics on all frames, preserving constant series in error estimates."""
import hashlib
import json

import numpy as np


def require(check, message):
    if not check:
        raise ValueError(message)


def read_json(path, sha=None):
    data = path.read_bytes()
    if sha:
        require(hashlib.sha256(data).hexdigest() == sha, path.name)
    return json.loads(data)


def stats(a, b):
    """Both matrices are [brain location, frame], b is the reference."""
    require(a.shape == b.shape and a.shape[1] == 184, "invalid frames")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "invalid signals")
    rmse = np.sqrt(np.mean((a - b) ** 2))
    rms = np.sqrt(np.mean(b ** 2))
    da = a - a.mean(1, keepdims=True)
    db = b - b.mean(1, keepdims=True)
    denom = np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1)
    valid = denom > 0
    r = np.einsum("ij,ij->i", da, db)[valid] / denom[valid]
    return dict(points=len(a), undefined=int((~valid).sum()),
                zero_candidate=int((~np.any(a, axis=1)).sum()), zero_reference=int((~np.any(b, axis=1)).sum()),
                mean_r=float(r.mean()) if len(r) else None,
                p05_r=float(np.quantile(r, .05)) if len(r) else None,
                median_r=float(np.median(r)) if len(r) else None,
                reference_rms=float(rms), rmse=float(rmse), nrmse=float(rmse / rms) if rms else None)
