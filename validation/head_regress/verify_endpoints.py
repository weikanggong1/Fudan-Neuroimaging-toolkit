#!/usr/bin/env python3
"""Independent audit of the saved HEAD 14-regressor BOLD endpoints.

Run once for each matching output and previous delivery. Inputs are read-only.
All correlations use temporal demeaning and the same new nuisance design.
The previous delivery is a baseline for comparison, not necessarily the
identical intermediate fed to the current regression.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import nibabel as nb
import numpy as np

MOTION = ("rot_x", "rot_y", "rot_z", "trans_x", "trans_y", "trans_z")
COLUMNS = ("white_matter", "csf") + MOTION + tuple("d_" + x for x in MOTION)
NAMES = ("Native", "MNI", "L_32k", "R_32k", "L_32k_sm2", "R_32k_sm2", "CIFTI")
MAX_P99 = 1e-3
MAX_PROJECTED = 1e-3


def require(test, message):
    if not test:
        raise ValueError(message)


def read_design(session):
    path = session / "func/nuisance.tsv"
    content = path.read_bytes()
    header = content.decode("utf-8-sig").splitlines()[0].split("\t")
    require(tuple(header) == COLUMNS, "Unexpected nuisance column names or order")
    x = np.loadtxt(path, skiprows=1, delimiter="\t", ndmin=2)
    require(x.shape[1] == 14 and len(x) > 15 and np.isfinite(x).all(), "Bad nuisance design")
    six = x[:, 2:8]
    diff = np.diff(six, axis=0, prepend=six[:1])
    require(np.allclose(diff, x[:, 8:], rtol=1e-8, atol=1e-10), "Incorrect motion derivatives")
    motion = path.with_name("motion.par")
    if motion.is_file():
        arr = np.loadtxt(motion, ndmin=2)
        require(arr.shape == six.shape and np.allclose(arr, six, atol=1e-8, rtol=2e-6),
                "Motion parameters do not match motion.par")
    sha = hashlib.sha256(content).hexdigest()
    meta = path.with_suffix(".json")
    report = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    require(report.get("design_sha256", sha) == sha, "Stale nuisance digest")
    require(np.all(np.ptp(x[:, :2], axis=0) > 0), "Constant tissue time course")
    varying = np.ptp(x, axis=0) > 0
    normalized = x - np.mean(x, axis=0)
    normalized[:, ~varying] = 0.
    normalized[:, varying] /= np.linalg.norm(normalized[:, varying], axis=0)
    # Independent rank-revealing pivoted QR, no pipeline imports.
    from scipy.linalg import qr
    q, r, _ = qr(normalized, mode="economic", pivoting=True)
    rank = int((np.abs(np.diag(r)) > max(x.shape) * np.finfo(float).eps * abs(r[0, 0])).sum())
    require(0 < rank < len(x) - 1 and report.get("nuisance_rank", rank) == rank,
            "Invalid nuisance rank or rank mismatch")
    info = dict(columns=header, design_sha256=sha, n_frames=len(x), rank=rank,
                residual_dof=len(x) - rank - 1, motion_checked=motion.is_file(),
                constants=[key for key, ok in zip(header, varying) if not ok],
                wm_voxels=report.get("wm_voxels"), csf_voxels=report.get("csf_voxels"))
    return normalized, q[:, :rank], info


def metrics(y, x, q):
    """Input is locations by time. Cover the entire image in bounded working blocks."""
    size, nt = y.shape
    require(nt == len(x) and size > 0, "Wrong time dimension")
    sd = np.empty(size)
    mean = np.empty(size)
    corr = np.empty((size, x.shape[1]), dtype=np.float32)
    proj = total = 0.
    for start in range(0, size, 8192):
        chunk = slice(start, min(size, start + 8192))
        a = np.array(y[chunk], dtype=np.float64, order="C", copy=True)
        require(np.isfinite(a).all(), "Nonfinite endpoint")
        mean[chunk] = a.mean(axis=1)
        a -= mean[chunk, None]
        ss = np.einsum("ij,ij->i", a, a)
        beta = a @ q
        total += float(ss.sum())
        proj += float(np.einsum("ij,ij->", beta, beta))
        norm = np.sqrt(ss)
        sd[chunk] = norm / np.sqrt(nt - 1)
        norm[norm == 0] = 1.
        corr[chunk] = np.abs(a @ x) / norm[:, None]
    # Suppress near-constant time courses in per-voxel correlations only.
    # The Frobenius ratio below still includes every voxel and every frame.
    positive = sd > np.maximum(1e-7, 32 * np.finfo(np.float32).eps * np.abs(mean))
    require(positive.any() and total > 0., "No time-varying endpoint data")
    floor = float(.05 * np.median(sd[positive]))
    keep = positive & (sd >= floor)
    maximum = corr[keep].max(axis=1)
    p50, p95, p99 = np.percentile(maximum, (50, 95, 99)).tolist()
    ratio = float(np.sqrt(proj / total))
    stats = dict(locations=size, varying=int(positive.sum()), retained=int(keep.sum()),
                 sd_floor=floor, median_sd=float(np.median(sd[keep])),
                 max_abs_r_median=p50, max_abs_r_p95=p95, max_abs_r_p99=p99,
                 max_abs_r_peak=float(maximum.max()),
                 p99_abs_r_by_column=dict(zip(COLUMNS, np.percentile(corr[keep], 99, axis=0).tolist())),
                 projected_rms_ratio=ratio,
                 within_limits=bool(p99 <= MAX_P99 and ratio <= MAX_PROJECTED))
    return stats, mean, sd, keep


def one(path, pattern):
    found = list(path.glob(pattern))
    require(len(found) == 1, f"Expected a unique {pattern} under {path}")
    return found[0]


def paths(visit):
    lr = visit / "func/surface/fsLR32k"
    p = {"Native": visit / "func/clean_native.nii.gz",
         "MNI": one(visit / "mni/func", "*desc-AROMA_bold.nii.gz"),
         "CIFTI": visit / "mni/func/surface/rest.91k.dtseries.nii"}
    for side in ("L", "R"):
        p[side + "_32k"] = lr / (side + ".rest.func.gii")
        p[side + "_32k_sm2"] = lr / (side + ".rest.sm2.func.gii")
    return p


def check_cifti(values, out, axis, space):
    """Check exact endpoint correspondence independently from nuisance residuals."""
    if space == "MNI":
        vox = axis.voxel[axis.volume_mask]
        chosen = out[tuple(vox.T)]
        dense = values[axis.volume_mask]
    else:
        key = "CIFTI_STRUCTURE_CORTEX_" + ("LEFT" if space[0] == "L" else "RIGHT")
        idx = axis.name == key
        require(np.any(idx), "No cortical axis for " + space)
        chosen = out[axis.vertex[idx]]
        dense = values[idx]
    delta = np.abs(chosen - dense)
    return dict(locations=len(dense), exactly_equal=bool((delta == 0).all()),
                max_abs_difference=float(delta.max()),
                rms_difference=float(np.sqrt(np.mean(np.square(delta, dtype=np.float64)))))


def evaluate(visit, x, q, frames, wanted=None):
    files = paths(visit)
    dense = nb.load(files["CIFTI"])
    require(isinstance(dense, nb.Cifti2Image) and dense.shape == (frames, 91282),
            "Expected one 91k dense time series per visit")
    axis = dense.header.get_axis(1)
    tr = float(dense.header.get_axis(0).step)
    require(np.isfinite(tr) and tr > 0 and axis.volume_mask.any(), "Invalid CIFTI time or volume axis")
    values = np.asarray(dense.dataobj).T
    result, checks, views, geometry = {}, {}, {}, {}
    for name in NAMES:
        image = nb.load(files[name])
        if name in ("Native", "MNI"):
            require(image.ndim == 4 and image.shape[3] == frames and
                    np.isclose(image.header.get_zooms()[3], tr, rtol=0, atol=.0001),
                    "NIfTI time/series mismatch in " + name)
            shape = image.shape[:3]
            geometry[name] = (shape, image.affine)
            if name == "MNI":
                require(shape == (91, 109, 91) and np.allclose(image.header.get_zooms()[:3], 2) and
                        tuple(axis.volume_shape) == shape and np.allclose(axis.affine, image.affine, atol=.001),
                        "MNI and CIFTI grids differ")
            data = np.asarray(image.dataobj)
            if name == "MNI":
                checks["volume"] = check_cifti(values, data, axis, name)
            y = data.reshape((-1, frames), order="F")
        elif name == "CIFTI":
            y = values
        else:
            require(len(image.darrays) == frames, "Wrong GIFTI frame count " + name)
            y = np.stack([a.data for a in image.darrays], axis=1)
            require(y.shape == (32492, frames), "Expected 32k GIFTI for " + name)
            if name.endswith("sm2"):
                checks[name] = check_cifti(values, y, axis, name)
        info, mu, sd, keep = metrics(y, x, q)
        info["path"] = str(files[name].relative_to(visit))
        info["matrix_shape"] = list(y.shape)
        result[name] = info
        print(visit.parent.name, name, "p99 %.4g  projected %.4g" %
              (info["max_abs_r_p99"], info["projected_rms_ratio"]), flush=True)
        if name == "MNI":
            if wanted is None:
                # Select one representative in-brain voxel near a fixed MNI coordinate,
                # without inspecting the magnitude of any before/after improvement.
                grid = np.argwhere(keep.reshape(shape, order="F"))
                nominal = nb.affines.apply_affine(np.linalg.inv(image.affine), [30, -16, 22])
                ijk = grid[np.argmin(np.sum((grid - nominal) ** 2, axis=1))]
            else:
                ijk = np.asarray(wanted)
            views["ijk"] = ijk.tolist()
            views["xyz"] = nb.affines.apply_affine(image.affine, ijk).tolist()
            views["signal"] = data[tuple(ijk)].astype(np.float64)
            views["mean"] = mu.reshape(shape, order="F")[:, :, ijk[2]].copy()
            views["sd"] = sd.reshape(shape, order="F")[:, :, ijk[2]].copy()
        if name in ("Native", "MNI"):
            del data
        del y, mu, sd, keep, image
    return result, checks, views, geometry, axis, tr


def figure(report, current, previous):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import matplotlib.colors as colors
    from matplotlib.gridspec import GridSpec
    fg, faint, bg, panel = "#e9f0f5", "#a7bdcf", "#101c28", "#182c3d"
    gold, cyan = "#efb269", "#50d6c3"
    fig = plt.figure(figsize=(14.8, 9.6), facecolor=bg)
    fig.text(.045, .947, "HEAD    /    Resting fMRI    /    WM + CSF + 12 motion",
             color=fg, weight="bold", fontsize=19)
    fig.text(.045, .91, "%s     %s     %d frames     TR %.3g s     Rank %d     Residual DOF %d" %
             (report["subject"], report["session"], report["n_frames"], report["tr_s"],
              report["rank"], report["residual_dof"]), fontsize=11, color=faint)
    fig.text(.95, .944, "PASS" if report["passed"] else "REVIEW", ha="right",
             color=cyan if report["passed"] else gold, weight="bold", fontsize=17)
    gs = GridSpec(2, 6, figure=fig, left=.06, right=.959, top=.843, bottom=.128,
                  wspace=.64, hspace=.40, height_ratios=[.87, 1])
    for i, key in enumerate(("mean", "sd")):
        ax = fig.add_subplot(gs[0, i])
        img = current[key]
        positive = img[img > 0]
        high = np.percentile(positive, 98.5) if len(positive) else 1.
        ax.imshow(img.T, origin="lower", cmap="gray" if i == 0 else "magma",
                  interpolation="nearest", vmin=0, vmax=high)
        ax.scatter(*current["ijk"][:2], s=66, linewidth=1.4, edgecolors=cyan, facecolors="none")
        ax.set_axis_off()
        ax.set_title("MNI mean" if i == 0 else "Temporal SD", fontsize=11, pad=10, color=fg)
        ax.text(.02, .035, "R", transform=ax.transAxes, color=fg, fontsize=9)
        ax.text(.91, .035, "L", transform=ax.transAxes, color=fg, fontsize=9)
    ax = fig.add_subplot(gs[0, 2:])
    ax.set_facecolor(panel)
    ts = np.arange(report["n_frames"]) * report["tr_s"]
    def title(axis, name):
        axis.set_title(name, color=fg, fontsize=12, loc="left", pad=13)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.tick_params(colors=faint, labelsize=10, length=0, pad=6)
    title(ax, "Matched BOLD trace at MNI (%d, %d, %d) mm" % tuple(np.rint(current["xyz"])))
    for where, values, color in (("Previous", previous, gold), ("Regressed", current, cyan)):
        trace = values["signal"]
        ax.plot(ts, trace - trace.mean(), c=color, label=where, lw=1.05)
    ax.legend(loc="upper right", ncol=2, fontsize=9, labelcolor=fg, facecolor=bg, framealpha=.8)
    ax.grid(color=faint, alpha=.12)
    ax.set_xlabel("Time (s)", color=faint)
    ax.set_ylabel("Signal, demeaned", color=faint)
    ax.set_xlim(0, ts[-1])
    ax = fig.add_subplot(gs[1, :3])
    title(ax, "P99 of maximum absolute correlation")
    ax.set_facecolor(panel)
    ticks = np.arange(len(NAMES))
    labels = ("Native", "MNI", "L fsLR", "R fsLR", "L sm2", "R sm2", "CIFTI")
    for step, key, color in ((-.14, "previous", gold), (.14, "current", cyan)):
        scores = [report[key][n]["max_abs_r_p99"] for n in NAMES]
        ax.scatter(np.maximum(1.e-9, scores), ticks + step, color=color, s=22,
                   label="Previous" if step < 0 else "Regressed", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(6.e-10, 1.3)
    ax.set_ylim(len(NAMES) - .55, -.5)
    ax.axvline(MAX_P99, color=fg, alpha=.43, lw=1., ls="--")
    ax.set_yticks(ticks, labels)
    ax.grid(axis="x", color=faint, alpha=.14)
    ax = fig.add_subplot(gs[1, 3:])
    title(ax, "Residual P99 |r| by regressor")
    heat = np.asarray([[report["current"][n]["p99_abs_r_by_column"][k] for k in COLUMNS] for n in NAMES])
    hm = ax.imshow(np.maximum(heat, 1.e-9), norm=colors.LogNorm(vmin=1.e-9, vmax=1.e-3),
                   cmap="viridis", aspect="auto", interpolation="nearest")
    names = ["WM", "CSF", "Rx", "Ry", "Rz", "Tx", "Ty", "Tz"]
    names += ["d" + name for name in names[2:]]
    ax.set_xticks(range(14), names, rotation=50)
    ax.set_yticks(ticks, labels)
    bar = fig.colorbar(hm, ax=ax, shrink=.94, pad=.02, fraction=.046)
    bar.ax.tick_params(colors=faint, labelsize=9)
    bar.outline.set_visible(False)
    fig.text(.06, .037, "Previous and regressed outputs use the same design. Dashed line at |r| = 0.001. "
             "Near-constant traces excluded from percentiles only.", color=faint, fontsize=10)
    return fig


def audit(session, previous):
    require(session.resolve() != previous.resolve(), "Expected a different previous result")
    for p in (session, previous):
        require(p.is_dir(), "Missing session " + str(p))
    for p in (session, previous):
        if p.parent.name.startswith("sub-") and session.parent.name.startswith("sub-"):
            require(p.parent.name == session.parent.name and p.name == session.name,
                    "Previous result from another subject or pipeline")
    require(not list((session / "mni/func").glob("*preAROMA*bold.nii*")), "Unregressed MNI BOLD present")
    x, q, report = read_design(session)
    new, check, views, grids, axis, tr = evaluate(session, x, q, len(x))
    old, check0, views0, grids0, axis0, tr0 = evaluate(previous, x, q, len(x), views["ijk"])
    for k in grids:
        require(grids[k][0] == grids0[k][0] and np.allclose(grids[k][1], grids0[k][1], atol=.001),
                "Previous grid mismatch " + k)
    require(np.isclose(tr, tr0, atol=.0001) and axis == axis0, "Previous grayordinate axis mismatch")
    report.update(subject=session.parent.name, session=session.name, tr_s=tr, current=new,
                  previous=old, cifti_correspondence=check, previous_cifti_correspondence=check0,
                  example_mni_mm=views["xyz"], example_ijk=views["ijk"],
                  criteria=dict(max_p99_abs_r=MAX_P99, max_projected_rms_ratio=MAX_PROJECTED,
                                projected_rms_ratio="Frobenius norm of nuisance projection divided by norm of demeaned data, all locations",
                                p99="99th percentile of per-location maximum absolute correlation over 14 columns",
                                stable="SD above max(1e-7, 32*eps32*|mean|) and at least 5% of median SD in that set"),
                  baseline="Previous delivered data evaluated against the same new design",
                  passed=all(row["within_limits"] for row in new.values()))
    return report, views, views0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("session", "previous", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(args.previous.resolve() not in (out, *out.parents), "Previous visit is read-only")
    out.mkdir(exist_ok=True, parents=True)
    report, current, previous = audit(args.session, args.previous)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        os.environ.setdefault("MPLCONFIGDIR", str(folder / "mpl"))
        chart = figure(report, current, previous)
        chart.savefig(folder / "nuisance_endpoints.png", dpi=140)
        (folder / "nuisance_endpoints.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for suffix in ("png", "json"):
            (folder / ("nuisance_endpoints." + suffix)).replace(out / ("nuisance_endpoints." + suffix))
    print("Verified" if report["passed"] else "Regression residual exceeds tolerance", out, flush=True)
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
