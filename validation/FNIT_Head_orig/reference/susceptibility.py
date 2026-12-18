"""HEAD multi-echo GRE. Native-space magnitude fitting and guarded phase export."""
import argparse
import json
import math
import os
from pathlib import Path
import re

import nibabel as nib
import numpy as np


def metadata(path):
    return json.loads(path.with_name(path.name[:-7] + ".json").read_text(encoding="utf-8"))


def load3d(path, ref=None):
    image = nib.load(str(path))
    if len(image.shape) != 3 or not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8:
        raise ValueError(f"Invalid native 3D image or affine: {path}")
    if ref is not None and (image.shape != ref.shape or not np.allclose(image.affine, ref.affine, rtol=0, atol=1e-3)):
        raise ValueError(f"Geometry mismatch (no automatic resampling): {path}")
    return image


def discover(session):
    # Each file must carry the HEAD per-image sidecar. Never mix different runs.
    pattern = re.compile(r"(.+)_echo-([0-9]+)_part-(mag|phase)_MEGRE\.nii\.gz$")
    found = {}
    for path in sorted((session / "anat").glob("*_MEGRE.nii.gz")):
        match = pattern.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected HEAD MEGRE naming: {path.name}")
        base, number, part = match.groups()
        group = found.setdefault(base, {})
        key = (int(number), part)
        if key in group:
            raise ValueError(f"Duplicate echo: {path.name}")
        group[key] = path
    if len(found) != 1:
        raise ValueError(f"Expected a single HEAD MEGRE run, got {len(found)}")
    base, entries = next(iter(found.items()))
    indices = sorted(i for i, k in entries if k == "mag")
    if len(indices) < 4 or indices != list(range(1, len(indices)+1)) or any(i not in indices for i, _ in entries):
        raise ValueError(f"Expected at least 4 consecutive magnitude echoes starting at 1, got {indices}")
    ref = load3d(entries[1, "mag"])
    records = []
    for i in indices:
        m = entries[i, "mag"]
        pm = entries.get((i, "phase"))
        load3d(m, ref)
        md = metadata(m)
        te = float(md["EchoTime"])
        field = float(md["MagneticFieldStrength"])
        if not (0 < te < 1 and 0 < field < 30):
            raise ValueError(f"Check EchoTime (s) and MagneticFieldStrength (T) in {m.name}")
        rec = dict(index=i, TE_s=te, field_T=field, magnitude=m.name, phase=None)
        if pm:
            load3d(pm, ref)
            pd = metadata(pm)
            if not np.isclose(float(pd["EchoTime"]), te, rtol=0, atol=1e-7) or not np.isclose(float(pd["MagneticFieldStrength"]), field):
                raise ValueError(f"Phase TE or field mismatch: {pm.name}")
            rec.update(phase=pm.name, phase_units=pd.get("Units", "unspecified"))
        records.append(rec)
    if np.any(np.diff([e["TE_s"] for e in records]) <= 0) or not np.allclose([e["field_T"] for e in records], records[0]["field_T"]):
        raise ValueError("TE must increase with echo number and field strength must be constant")
    return base, ref, records


def fit_block(y, te):
    """Voxel-wise monoexponential least squares in magnitude space, TE in seconds.

    Eliminate the intercept analytically. Bracket the best R2* on a coarse grid,
    then optimize the profile objective locally by golden-section search.
    """
    ok = np.isfinite(y) & (y > 0)
    data = np.where(ok, y, 0.).astype(np.float64)
    t = te - te[0]
    grid = np.r_[0., np.geomspace(1., 1000., 35)]
    b = np.exp(-t[:, None] * grid)
    scores = (data @ b) ** 2 / (ok.astype(float) @ (b ** 2))
    idx = np.argmax(scores, axis=1)
    lo, hi = grid[np.maximum(idx - 1, 0)], grid[np.minimum(idx + 1, len(grid) - 1)]

    def profile(r):
        basis = np.exp(-r[:, None] * t) * ok
        return np.sum(data * basis, axis=1) ** 2 / np.sum(basis * basis, axis=1)

    frac = (math.sqrt(5.) - 1.) / 2.
    a, c = hi - frac * (hi - lo), lo + frac * (hi - lo)
    fa, fc = profile(a), profile(c)
    for _ in range(21):
        left = fa > fc
        lo, hi = np.where(left, lo, a), np.where(left, c, hi)
        new = np.where(left, hi - frac * (hi - lo), lo + frac * (hi - lo))
        fn = profile(new)
        a, c = np.where(left, new, c), np.where(left, a, new)
        fa, fc = np.where(left, fn, fc), np.where(left, fa, fn)
    r = (lo + hi) * .5
    b = np.exp(-r[:, None] * t) * ok
    amp = np.sum(data * b, axis=1) / np.sum(b * b, axis=1)
    s0 = amp * np.exp(te[0] * r)
    n = ok.sum(axis=1)
    sse = np.sum((data - b * amp[:, None]) ** 2, axis=1)
    sst = np.sum((data - ok * (np.sum(data, axis=1) / n)[:, None]) ** 2, axis=1)
    rsq = 1. - sse / np.maximum(sst, 1.e-20)
    good = (r > 1) & (r < 999.99) & (s0 > 0) & (rsq > 0) & np.isfinite(s0)
    return good, (1000. / r, r, s0, np.sqrt(sse / n), rsq)


def save_image(out, ref, filename, x):
    h = ref.header.copy()
    h.set_data_dtype(x.dtype)
    h["descrip"] = h["aux_file"] = ""
    h["cal_min"] = h["cal_max"] = 0.
    img = nib.Nifti1Image(x, ref.affine, h)
    img.header.set_slope_inter(1., 0.)
    for name in ("sform", "qform"):
        matrix, code = getattr(ref, "get_" + name)(coded=True)
        getattr(img, "set_" + name)(matrix, int(code))
    if x.ndim == 4:
        img.header.set_xyzt_units(ref.header.get_xyzt_units()[0], "unknown")
        img.header["pixdim"][4] = 1.
    temp = out / (".tmp-" + str(os.getpid()) + "-" + filename)
    nib.save(img, str(temp))
    os.replace(temp, out / filename)


def magnitude(session, out, ref, records):
    te = np.asarray([e["TE_s"] for e in records])
    volsize = np.prod(ref.shape)
    y = np.empty((volsize, len(te)), dtype=np.float32)
    for i, rec in enumerate(records):
        a = load3d(session / "anat" / rec["magnitude"], ref)
        y[:, i] = a.get_fdata(dtype=np.float32, caching="unchanged").ravel()
    ne = (np.isfinite(y) & (y > 0)).sum(axis=1, dtype=np.uint8)
    e1 = y[:, 0]
    foreground = np.isfinite(e1) & (e1 > 0)
    if not foreground.any():
        raise ValueError("First echo contains no positive magnitudes")
    threshold = .01 * float(np.percentile(e1[foreground], 99))
    voxels = np.flatnonzero(foreground & (ne >= 4) & (e1 >= threshold))
    mask = np.zeros(volsize, dtype=np.uint8)
    names = ["T2star_ms", "R2star_Hz", "S0", "fit_rmse", "fit_r_squared"]
    outputs = {k: np.zeros(volsize, dtype=np.float32) for k in names}
    for start in range(0, len(voxels), 32768):
        ii = voxels[start:start+32768]
        good, estimates = fit_block(y[ii], te)
        mask[ii[good]] = 1
        for k, value in zip(names, estimates):
            outputs[k][ii[good]] = value[good]
    if not mask.any():
        raise ValueError("No voxel had a valid decaying fit")
    outputs.update(magnitude_echo1=e1, valid_echo_count=ne, fit_mask=mask)
    for k, values in outputs.items():
        save_image(out, ref, k + ".nii.gz", values.reshape(ref.shape))
    qc = dict(method="unweighted nonlinear least squares S(TE)=S0*exp(-TE*R2star)",
              units=dict(T2star_ms="ms", R2star_Hz="1/s", S0="arbitrary", fit_rmse="arbitrary"),
              minimum_positive_finite_echoes=4, first_echo_cutoff=threshold,
              candidate_voxels=len(voxels), fitted_voxels=int(mask.sum()),
              min_rate_exclusive=1., max_rate_exclusive=999.99,
              fit_mask_is_brain_mask=False, outside_fit_mask_value=0,
              fit_r_squared_p05_p50_p95=np.percentile(outputs["fit_r_squared"][mask > 0], [5, 50, 95]).tolist())
    return qc, mask.reshape(ref.shape)


def auxiliary(folder, ref):
    summary = []
    if folder:
        for p in sorted((folder / "scanner").glob("*.nii.gz")):
            if not re.search(r"_(SWIcombined|SWI|QSM|DeltaP|LocalP)\.nii\.gz$", p.name):
                continue
            image = load3d(p)
            same = image.shape == ref.shape and np.allclose(image.affine, ref.affine, rtol=0, atol=1e-3)
            entry=dict(file=p.name, source="scanner", aligned_grid=bool(same), used_for_fitting=False)
            if p.name.endswith('_QSM.nii.gz'):
                entry['unit_provenance']='QSM_vendor.json'
            else:
                entry['units_confirmed']=False
            summary.append(entry)
    return summary


def run(args):
    session, out = args.session.resolve(), args.out.resolve()
    if not session.is_dir() or session == out or session in out.parents:
        raise ValueError("Pass an existing BIDS session and a separate derivative output directory")
    if args.supplemental and args.supplemental.resolve().parts[-2:] != session.parts[-2:]:
        raise ValueError("The supplemental session subject/session does not match the raw BIDS session")
    base, ref, records = discover(session)
    confirmed = args.confirm_unfiltered and args.phase_sign is not None and args.phase_scale is not None
    if args.phase_scale is not None and not (math.isfinite(args.phase_scale) and args.phase_scale > 0):
        raise ValueError("--phase-scale must be positive, finite radians per stored unit")
    if confirmed and any(e["phase"] is None for e in records):
        raise ValueError(f"All {len(records)} paired phase echoes are required for calibrated export")
    if not confirmed and (out / "phase_radians.nii.gz").exists():
        raise ValueError("Old calibrated data in this folder. Choose a fresh output directory")
    out.mkdir(exist_ok=True, parents=True)
    qc, mask = magnitude(session, out, ref, records)
    phase = dict(status="not_calibrated", qsm_inversion=False, swi_reconstruction=False)
    data = np.empty(ref.shape + (len(records),), dtype=np.float32) if confirmed else None
    for i, rec in enumerate(records):
        if not rec["phase"]:
            continue
        raw = load3d(session / "anat" / rec["phase"], ref).get_fdata(dtype=np.float32, caching="unchanged")
        vals = raw[np.isfinite(raw)]
        rec["phase_range"] = [float(vals.min()), float(vals.max())] if vals.size else None
        if confirmed:
            if not np.isfinite(raw).all() or np.ptp(vals) == 0:
                raise ValueError("Calibrated export requires finite, nonconstant phase volumes")
            data[..., i] = (raw * (args.phase_sign * args.phase_scale) + np.pi) % (2 * np.pi) - np.pi
    if confirmed:
        phase.update(status="user_calibrated_wrapped_radians", rad_per_unit=args.phase_scale, sign=args.phase_sign)
        save_image(out, ref, "phase_radians.nii.gz", data)
        info = dict(Units="rad", EchoTime=[e["TE_s"] for e in records], MagneticFieldStrength=records[0]["field_T"],
                    FourthDimension="echo", Wrapped=True, PhaseScale=args.phase_scale, PhaseSign=args.phase_sign)
        (out / "phase_radians.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        # Repeated echo spacings permit an internal consistency check but not sign calibration.
        te = np.array(info["EchoTime"])
        if np.allclose(te[2:] - te[:-2], te[2] - te[0], rtol=0., atol=1.e-7):
            total = np.zeros(ref.shape, dtype=np.complex64)
            for i in range(len(records)-2):
                total += np.exp(1j * (data[..., i+2] - data[..., i]))
            phase.update(repeated_spacing_s=float(te[2] - te[0]),
                         spatial_median_phase_difference_coherence=float(np.median(np.abs(total[mask > 0])) / (len(records)-2)))
    record = dict(series=base, shape=ref.shape, echoes=records, magnitude_fit=qc, phase_processing=phase,
                  supplemental_scanner_maps=auxiliary(args.supplemental, ref))
    tmp = out / (".susceptibility-%d.json" % os.getpid())
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(tmp, out / "susceptibility.json")
    print(f"MEGRE: {qc['fitted_voxels']}/{qc['candidate_voxels']} fitted voxels, phase {phase['status']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--supplemental", type=Path)
    p.add_argument("--phase-scale", type=float, help="Positive radians per unit after NIfTI scaling")
    p.add_argument("--phase-sign", type=int, choices=(-1, 1), help="Sign for positive frequency accumulating positive phase")
    p.add_argument("--confirm-unfiltered", action="store_true", help="Confirm unfiltered, coil-combined phase source")
    run(p.parse_args())


if __name__ == "__main__":
    main()
