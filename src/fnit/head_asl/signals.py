"""Summarize measured ASL signal separately from calibrated IDPs."""
import csv
import math
from pathlib import Path

import numpy as np


COLUMNS = ("Region", "Measure", "PLD_s", "Value", "Units", "Nvoxels", "Source")
UNITS = {
    "deltaM": "scanner units",
    "deltaM_over_M0": "ratio",
    "vendor_CBF": "unconfirmed scanner units",
    "conditional_ATT": "s",
    "conditional_relative": "difference signal units/s",
}


def signal_rows(region, mask, signal, source, pld_s=None, m0=None, measure="deltaM"):
    """Return arithmetic means in one ROI from same-grid 3D arrays or tensors.

    Supply a binary tissue/coverage mask. For conditional maps also intersect
    it with the reliable-fit mask. With M0, average voxelwise deltaM/M0 over
    finite, positive M0 only. No physical calibration or IDP assignment occurs.
    """
    if measure not in UNITS or measure == "deltaM_over_M0" or (m0 is not None and measure != "deltaM"):
        raise ValueError("Invalid ASL measure or incompatible M0")
    if pld_s is not None and (not math.isfinite(pld_s) or pld_s < 0):
        raise ValueError("PLD must be finite and nonnegative in seconds")
    if hasattr(signal, "device") and hasattr(signal, "detach"):
        import torch
        def array(data):
            return torch.as_tensor(data, device=signal.device)
        finite = torch.isfinite
        precision = torch.float64
    else:
        array, finite, precision = np.asarray, np.isfinite, np.float64
    mask, signal = array(mask), array(signal)
    m0 = None if m0 is None else array(m0)
    if mask.ndim != 3 or any(v is not None and v.shape != mask.shape for v in (signal, m0)):
        raise ValueError("Expected matching 3D ASL arrays")
    if str(mask.dtype) not in ("bool", "torch.bool") and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Expected binary ASL mask")
    valid = (mask != 0) & finite(signal)

    def summarize(key, values):
        count = len(values)
        return dict(Region=region, Measure=key, PLD_s=math.nan if pld_s is None else float(pld_s),
                    Value=float(values.mean(dtype=precision)) if count >= 10 else math.nan,
                    Units=UNITS[key], Nvoxels=count, Source=source)

    rows = [summarize(measure, signal[valid])]
    if m0 is not None:
        valid = valid & finite(m0) & (m0 > 0)
        ratio = signal[valid] / m0[valid]
        rows.append(summarize("deltaM_over_M0", ratio[finite(ratio)]))
    return rows


def write_signals(path, rows):
    """Write a standalone signal CSV. Missing delays and estimates use nan."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
