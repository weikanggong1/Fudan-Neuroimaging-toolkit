"""Read-only phase consistency audit for HEAD. Only a summary JSON is emitted."""
import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sidecar(p):
    return json.loads(p.with_name(p.name[:-7] + ".json").read_text(encoding="utf-8"))


def pct(x, levels=(0, 1, 50, 99, 100)):
    a = np.asarray(x)
    a = a[np.isfinite(a)]
    return np.percentile(a, levels).tolist() if a.size else None


def read(path, reference):
    img = nib.load(str(path))
    require(img.shape == reference.shape and np.allclose(img.affine, reference.affine,
            rtol=0., atol=1e-3), "Different native-space grid: " + path.name)
    return img.get_fdata(dtype=np.float32, caching="unchanged").ravel()


def analyze(d, vendor, indices):
    # Fixed samples across all hypotheses. Every selected voxel has all six pairs.
    count = len(indices)
    if not count:
        return {"voxels": 0, "sampled": 0, "scores": []}
    if count > 100000:
        indices = np.random.default_rng(0).choice(indices, size=100000, replace=False)
    diff = d[indices].astype(np.float64)
    delta = vendor[indices].astype(np.float64)
    result = dict(voxels=count, sampled=len(indices), scores=[])
    # Relative statistics only. DeltaP and raw phase scales can differ.
    tests = {f"pi/{n}": np.pi / n for n in (1800, 2048, 4096)}
    if np.max(np.abs(delta)) <= np.pi + 0.1:
        tests["radians"] = 1.
    for n in (1800, 2048, 4096):
        a = np.pi / n
        x = diff * a
        z = np.exp(1j * x).mean(axis=1)
        coherent = np.abs(z)
        center = np.angle(z)
        within = np.abs(np.angle(np.exp(1j * (x - center[:, None]))))
        fits = []
        for label, b in tests.items():
            for sign in (+1, -1):
                # Residual = wrap((phase[i+2] - phase[i]) * scale - sign * DeltaP * b)
                residual = (x - (sign * b * delta)[:, None] + np.pi) % (2*np.pi) - np.pi
                absolute = np.abs(residual)
                resultant = np.exp(1j * residual).mean()
                fits.append(dict(delta_scale=label, relative_sign=sign,
                                 median_abs_rad=float(np.median(absolute)),
                                 p90_abs_rad=float(np.percentile(absolute, 90)),
                                 mean_abs_rad=float(absolute.mean()),
                                 circular_bias_rad=float(np.angle(resultant)),
                                 mean_cosine=float(resultant.real),
                                 pair_median_abs_rad=np.median(absolute, axis=0).tolist()))
        fits.sort(key=lambda v: v["mean_abs_rad"])
        result["scores"].append(dict(phase_scale=f"pi/{n}",
            mean_coherence=float(coherent.mean()), median_coherence=float(np.median(coherent)),
            median_internal_abs_rad=float(np.median(within)),
            mean_internal_abs_rad=float(within.mean()),
            delta_fits_by_mean_abs_rad=fits))
    return result


def run(args):
    session, supplemental, gre, out = [getattr(args, k).resolve()
                                       for k in ("session", "supplemental", "gre", "out")]
    require(session.parts[-2:] == supplemental.parts[-2:], "Subject/session mismatch")
    require(out.suffix == ".json" and session not in out.parents and supplemental not in out.parents,
            "Use a new JSON path outside both input trees")
    require(not out.exists(), "Requested output already exists")
    prefix = "_".join(session.parts[-2:])
    table = {}
    for path in sorted((session / "anat").glob("*_MEGRE.nii.gz")):
        hit = re.fullmatch(r"(.+)_echo-(\d+)_part-(mag|phase)_MEGRE\.nii\.gz", path.name)
        require(hit and path.name.startswith(prefix+"_"), "Ambiguous MEGRE name: "+path.name)
        key = (int(hit[2]), hit[3])
        require(key not in table, "Multiple MEGRE runs in one session")
        table[key] = path
    require(set(table) == {(i, k) for i in range(1, 9) for k in ("mag", "phase")},
            "Expected 8 magnitude and 8 phase echoes")
    require(len({p.name.split("_echo-")[0] for p in table.values()}) == 1, "Mixed MEGRE runs")
    ref = nib.load(str(table[1, "mag"]))
    require(len(ref.shape) == 3 and np.isfinite(ref.affine).all(), "Invalid 3D reference")
    times, fields = [], []
    for i in range(1, 9):
        m, p = [sidecar(table[i, k]) for k in ("mag", "phase")]
        require(abs(m["EchoTime"]-p["EchoTime"]) < 1e-7, "Echo pair TE mismatch")
        times.append(float(p["EchoTime"]))
        fields.extend([float(m["MagneticFieldStrength"]), float(p["MagneticFieldStrength"])])
    require(np.allclose(fields, fields[0]), "Mixed field strengths")
    te = np.asarray(times)
    require((np.diff(te)>0).all() and np.allclose(te[2:]-te[:-2], .0057, atol=1e-7, rtol=0),
            "This audit expects six lag-two intervals of 5.7 ms")
    dp_file = supplemental / "scanner" / (prefix+"_DeltaP.nii.gz")
    from gre_scanner import ppb_proof
    ppb_proof(gre)
    qs_file = gre / "QSM_vendor.nii.gz"
    delta, qsm = read(dp_file, ref), read(qs_file, ref)
    dp_meta = sidecar(dp_file)
    if "EchoTime" in dp_meta:
        require(np.isclose(dp_meta["EchoTime"], .0057, atol=1e-7), "Unexpected DeltaP TE")
    require(np.isfinite(delta).any() and np.nanmax(delta)>np.nanmin(delta), "Empty DeltaP map")
    first = read(table[1, "mag"], ref)
    require(np.array_equal(first, read(gre/"magnitude_echo1.nii.gz", ref)), "Wrong GRE fit for this input")
    rsq = read(gre/"fit_r_squared.nii.gz", ref)
    fit = read(gre/"fit_mask.nii.gz", ref) > 0
    rate = read(gre/"R2star_Hz.nii.gz", ref)
    t2s = read(gre/"T2star_ms.nii.gz", ref)
    require(fit.any() and np.allclose((rate[fit]*t2s[fit]), 1000., rtol=1e-4),
            "Inconsistent fitted T2* and R2* or empty fit mask")
    threshold = float(np.percentile(first[fit],99)*.1)
    ok = fit & (rsq>=.8) & (first>=threshold) & np.isfinite(delta)
    for i in range(2,9):
        mag = read(table[i, "mag"], ref)
        ok &= np.isfinite(mag) & (mag>0)
    voxels = np.flatnonzero(ok)
    require(voxels.size, "No reliable magnitude voxels available")
    phases = np.empty((len(voxels),8), dtype=np.float32)
    ranges = []
    for i in range(1,9):
        v = read(table[i, "phase"], ref)
        phases[:, i-1] = v[voxels]
        ranges.append(pct(v))
    valid = np.isfinite(phases).all(axis=1)
    voxels, phases = voxels[valid], phases[valid]
    require(len(voxels), "No finite phase data available")
    d = phases[:,2:] - phases[:,:-2]
    q, v = qsm[voxels], delta[voxels]
    # A phase jump in some but not all lag-two pairs. The threshold uses the
    # measured central span, independent of all tested conversion factors.
    low, high = np.percentile(phases, [.1,99.9])
    span = float(high-low)
    require(span>0, "Constant phase")
    wrap = (np.ptp(d,axis=1)>.75*span) & (np.max(np.abs(d),axis=1)>.5*span)
    support = np.isfinite(q) & (q!=0)
    require(np.isfinite(v).all(), "Invalid scanner phase difference")
    results = dict(
        purpose="Numerical consistency of nominal phase scales with six repeated echo spacings and scanner DeltaP.",
        limitations=["No absolute phase sign, units, filtering status or QSM validity established.",
                     "QSM values are not phase differences. Nonzero QSM support is a sensitivity subset only.",
                     "Large dispersion can reflect noise, not only wrapping. No automatic calibration is selected."],
        coordinates="NIfTI-scaled phase and DeltaP, QSM in ppb, no resampling or interpolation",
        QSMUnits="ppb",
        acquisition=dict(echo_times_s=times, field_T=fields[0], delay_s=.0057,
                         pairs=[[i,i+2] for i in range(1,7)], delta_echo_time_s=dp_meta.get("EchoTime")),
        masks=dict(fit_voxels=int(fit.sum()), valid_voxels=len(voxels),
                   magnitude_rule="fit, R2 goodness >= 0.8, echo1 >= 10% of fitted P99, all eight magnitudes positive",
                   min_first_echo=threshold, phase_p001_p999_span=span,
                   wrap_rule="lag-2 difference range > 75% of the empirical phase span and max absolute difference > 50% of that span",
                   qsm_nonzero_voxels=int(support.sum()), delta_nonzero_voxels=int((v!=0).sum())),
        raw_percentiles_0_1_50_99_100=dict(phase_all_echoes=ranges, DeltaP=pct(v), QSM=pct(q),
                                          QSM_on_wrap_sensitive=pct(q[wrap]), DeltaP_on_wrap_sensitive=pct(v[wrap])),
        score_definition="wrap((phase_later - phase_earlier)*phase_scale - relative_sign*DeltaP*delta_scale), in radians. Internal coherence averages six unit phasors per voxel. Samples capped at 100000 voxels per subset with seed 0.",
        wrap_sensitive=analyze(d,v,np.flatnonzero(wrap)),
        wrap_sensitive_on_qsm=analyze(d,v,np.flatnonzero(wrap & support)),
        all_reliable=analyze(d,v,np.arange(len(voxels))))
    out.parent.mkdir(parents=True,exist_ok=True)
    payload = json.dumps(results,indent=2,allow_nan=False)+"\n"
    with out.open("x",encoding="utf-8") as fp:
        fp.write(payload)
    print("Phase consistency check:",len(voxels),"valid voxels,",int(wrap.sum()),"wrap-sensitive")
    for s in results["wrap_sensitive"]["scores"]:
        top=s["delta_fits_by_mean_abs_rad"][0]
        print(s["phase_scale"],"mean coherence",round(s["mean_coherence"],6),
              "DeltaP",top["delta_scale"],"sign",top["relative_sign"],
              "mean absolute residual (rad)",round(top["mean_abs_rad"],6))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("session","supplemental","gre","out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
