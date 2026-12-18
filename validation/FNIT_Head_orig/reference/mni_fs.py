"""Project completed HEAD FreeSurfer labels through scanner RAS into MNI152.

The MGZ to NIfTI conversion changes the container only. A single nearest-neighbour
applywarp call combines the FS-to-T1 prematrix with the anatomical warp.
"""
import hashlib
from pathlib import Path

import nibabel as nb
import numpy as np
from scipy.ndimage import binary_dilation


def _read(path):
    im = nb.load(str(path))
    if (len(im.shape) != 3 or not np.isfinite(im.affine).all()
            or abs(np.linalg.det(im.affine[:3, :3])) < 1e-8):
        raise ValueError("Invalid spatial geometry in " + path.name)
    if isinstance(im, nb.MGHImage) and not int(im.header["goodRASFlag"]):
        raise ValueError("Missing FreeSurfer scanner RAS in " + path.name)
    return im


def _same_grid(a, b):
    return a.shape == b.shape and np.allclose(a.affine, b.affine, rtol=0., atol=.002)


def _fsl_axes(im):
    """Voxel indices to FSL's radiological scaled millimetres."""
    dx, dy, dz = map(float, im.header.get_zooms()[:3])
    x = np.diag([dx, dy, dz, 1.])
    if np.linalg.det(im.affine[:3, :3]) > 0:
        x[0, 0] = -dx
        x[0, 3] = (im.shape[0] - 1) * dx
    return x


def _prematrix(src, t1):
    # Volume labels are in scanner RAS. Surface tkregister RAS is inapplicable.
    vox = np.linalg.solve(t1.affine, src.affine)
    mat = _fsl_axes(t1) @ vox @ np.linalg.inv(_fsl_axes(src))
    if not np.isfinite(mat).all() or not np.isclose(np.linalg.det(mat[:3, :3]), 1., atol=.005):
        raise ValueError("Invalid FS-to-T1 scaled-voxel matrix")
    return mat


def _labels(im, name, mask=False):
    v = np.asanyarray(im.dataobj)
    if not np.isfinite(v).all() or not np.any(v > 0):
        raise ValueError("Nonfinite or empty FreeSurfer image: " + name)
    if mask:
        return (v > 0).astype(np.uint8)
    if v.min() < 0 or v.max() > 32767 or (v.dtype.kind == "f" and not np.array_equal(v, np.round(v))):
        raise ValueError("FreeSurfer label values are not nonnegative int16 codes: " + name)
    return np.asarray(v, dtype=np.int16)


def _check_registration(seg, orig, t1, anat):
    # This recon-all branch uses one T1 with no longitudinal/cross-session transform.
    # Verify both the imported header and actual aseg overlap with the T1 brain.
    mask_im = _read(anat / "T1_mask.nii.gz")
    if not _same_grid(t1, mask_im):
        raise ValueError("T1 and anatomical mask are not on the same grid")
    mask = np.asanyarray(mask_im.dataobj) > 0
    flat = np.flatnonzero(seg)
    sample = flat[::max(1, len(flat)//50000)]
    xyz = np.column_stack(np.unravel_index(sample, seg.shape))
    vox = np.linalg.solve(t1.affine, orig.affine)
    ijk = np.rint(nb.affines.apply_affine(vox, xyz)).astype(int)
    inside = np.all((ijk >= 0) & (ijk < np.asarray(t1.shape)), axis=1)
    covered = np.count_nonzero(mask[tuple(ijk[inside].T)]) / len(ijk)
    if covered < .75:
        raise ValueError(f"FS aseg / T1 mask coverage too low ({covered:.3f}), refusing MNI projection")
    return covered


def _check_region(seg, labels, ids, name):
    """Reject spatially displaced subregions, including hemisphere swaps."""
    pos = np.nonzero(labels)
    box = tuple(slice(max(0, int(k.min())-4), int(k.max())+5) for k in pos)
    target = np.isin(seg[box], ids)
    near = binary_dilation(target, iterations=4)
    fraction = float(near[labels[box] > 0].mean())
    if fraction < .5:
        raise ValueError(f"Insufficient local agreement with the corresponding aseg region: {name} ({fraction:.3f})")
    return fraction


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extra(extra, fs):
    # Only native FreeSurfer voxel-space labels are supported. The cropped
    # higher-resolution subregion volumes can have a different origin or grid.
    scripts = extra / "scripts"
    record = scripts / "head_input.sha256"
    hashes = {parts[1].lstrip("*"): parts[0] for line in record.read_text().splitlines()
              if len(parts := line.split(maxsplit=1)) == 2}
    if not hashes.get("aseg.mgz") or hashes["aseg.mgz"] != _sha(fs/"mri/aseg.mgz"):
        raise ValueError("Additional segmentations do not match this visit's original aseg")
    flavor = (scripts / "head_mode").read_text().strip()
    if flavor not in ("T1", "T1-AN"):
        raise ValueError("Unknown FreeSurfer subregion analysis mode")
    for kind, label, name, region in (
        ("thalamus", "FSthalamicNuclei", "ThalamicNuclei.v12.T1", (10, 49)),
        ("brainstem", "FSbrainstem", "brainstemSsLabels.v12", (16,)),
        ("hippoamyg", "FShippoAmygL", f"lh.hippoAmygLabels-{flavor}.v21", (17, 18)),
        ("hippoamyg", "FShippoAmygR", f"rh.hippoAmygLabels-{flavor}.v21", (53, 54)),
    ):
        path = extra / "mri" / (name + ".FSvoxelSpace.mgz")
        if not (scripts / ("head_" + kind + ".ok")).is_file() or not path.is_file():
            print(f"Skipping {label}: no validated FSvoxelSpace label image", flush=True)
            continue
        yield label, path, region


def generate(out, resources, stage, writer):
    """Send verified labels to the common MNI writer, without a T1-grid reslice."""
    if stage not in ("freesurfer", "fs_extra"):
        raise ValueError("Unexpected FreeSurfer stage: " + stage)
    out = Path(out)
    subject = out.parent.name + "_" + out.name
    fs = out / "subjects" / subject
    mri = fs / "mri"
    anat = out / "anat"
    warp = anat / "T1_to_MNI_warp.nii.gz"
    if not (fs/"scripts/recon-all.done").is_file() or not warp.is_file():
        raise FileNotFoundError("Completed recon-all and T1-to-MNI warp are required")
    t1 = _read(anat / "T1.nii.gz")
    orig = _read(mri / "orig.mgz")
    if not any(p.is_file() and _same_grid(_read(p), t1)
               for p in (mri/"orig/001.mgz", mri/"rawavg.mgz")):
        raise ValueError("Cannot verify the reconstruction's imported T1 scanner geometry")
    aseg = _read(mri / "aseg.mgz")
    if not _same_grid(orig, aseg):
        raise ValueError("aseg and orig do not share the conformed FreeSurfer grid")
    seg = _labels(aseg, "aseg.mgz")
    coverage = _check_registration(seg, orig, t1, anat)
    if stage == "freesurfer":
        jobs = []
        for label, name in (
            ("FSaseg", "aseg"), ("FSaparcAseg", "aparc+aseg"),
            ("FSaparcA2009sAseg", "aparc.a2009s+aseg"),
            ("FSaparcDKTAseg", "aparc.DKTatlas+aseg"),
            ("FSwmparc", "wmparc"), ("FSbrainMask", "brainmask"),
        ):
            path = mri / (name + ".mgz")
            if not path.is_file() and name not in ("aseg", "aparc+aseg", "brainmask"):
                print(f"Skipping {label}: {path.name} absent", flush=True)
                continue
            jobs.append((label, path, None))
    else:
        jobs = list(_extra(out/"fs_extra"/"subjects"/subject, fs))
        if not jobs:
            raise ValueError("No completed, spatially verified FreeSurfer subregion images")
    tmp = Path(writer.tmp)
    qc = dict(aseg_in_T1_mask_fraction=coverage, native_orig_shape=[int(n) for n in orig.shape],
              scanner_ras_to_t1="identity", labels={})
    for label, path, region in jobs:
        im = _read(path)
        if not _same_grid(orig, im):
            raise ValueError(f"{path.name} does not match the FreeSurfer orig grid")
        mask = label == "FSbrainMask"
        values = seg if label == "FSaseg" else _labels(im, path.name, mask)
        note = (f"FreeSurfer mri/{path.name}. Scanner RAS to working T1, then FNIRT in "
                f"one nearest-neighbour resampling. Native aseg inside T1 mask {coverage:.3f}.")
        item = dict(source=str(path.relative_to(out)), nonzero_native=int(np.count_nonzero(values)))
        if region is not None:
            agreement = _check_region(seg, values, region, path.name)
            item["nearby_aseg_fraction"] = agreement
            note += f" Nearby aseg support {agreement:.3f}."
        volume = nb.Nifti1Image(values, im.affine)
        volume.set_sform(im.affine, 1)
        volume.set_qform(im.affine, 1)
        volume.header.set_xyzt_units("mm")
        src, pre = tmp / (label + ".nii.gz"), tmp / (label + ".mat")
        nb.save(volume, src)
        matrix = _prematrix(volume, t1)
        np.savetxt(pre, matrix, fmt="%.12g")
        item["flirt_prematrix"] = matrix.tolist()
        result = writer.image(label, src, warp=warp, premat=pre, interp="nn",
                              kind="mask" if mask else "label", unit="binary" if mask else "index",
                              source_tag=item["source"], note=note)
        if result is not None:
            target = np.asanyarray(nb.load(result).dataobj)
            item["nonzero_mni"] = int(np.count_nonzero(target))
            if not item["nonzero_mni"]:
                raise ValueError("FreeSurfer result empty in MNI: " + label)
            before, after = np.unique(values), np.unique(target)
            item["lost_nonzero_labels"] = np.setdiff1d(before[before > 0], after).astype(int).tolist()
        qc["labels"][label] = item
    return qc
