"""CUDA auxiliary labels and in-memory brain.finalsurfs for the mesh profile."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import nibabel as nib
import numpy as np
import torch

from fnit.synthmorph import SynthMorph
from .aux_seg import MCA_MODEL, VSINUS_MODEL, VSINUS_ROWS, _crop_start, _lta_matrix, _resample_prior
from .mgh_compat import save_same_dtype_mgh
from .mni_aux_chain import TEMPLATE_DIR, validate_mni_aux_assets, write_mni_voxel_lta
from .mri_mask_gpu import mask_tensor
from .profiling import record_network_forward
from .sclimbic import LimbicUNet, _cleanup, _etiv_from_lta, _fit_shape, _orient
from .wm_edits_gpu import amygdala_cortex_junction_gpu


def _load(path, device, like=None):
    if torch.device(device).type != "cuda":
        raise ValueError("The mesh profile requires CUDA")
    image = nib.load(str(path))
    if (not isinstance(image, nib.MGHImage) or len(image.shape) != 3 or
            (like is not None and (like.shape != image.shape or
             not np.allclose(like.affine, image.affine, rtol=0, atol=1e-4)))):
        raise ValueError(f"Expected an aligned 3D MGH volume: {path}")
    # Convert MGH storage order once at the I/O boundary.
    values = np.asarray(image.dataobj)
    host = np.asarray(values, dtype=values.dtype.newbyteorder("="))
    return image, torch.as_tensor(host, device=device).contiguous()


def _affine(subject, weights, assets, device, forwards):
    """Keep FNIT's voxel bounds and affine policy, without two unused output images."""
    path = subject / "mri/orig.mgz"
    orig, data = _load(path, device)
    nz = data != 0
    bounds = []
    for axis, side in enumerate(data.shape):
        mask = nz.any(dim=tuple(a for a in range(3) if a != axis)).int()
        bounds.extend((mask.argmax(), side - 1 - mask.flip(0).argmax()))
    positions = torch.stack([*bounds, nz.any()]).tolist()
    if not positions[-1]:
        raise ValueError("orig.mgz has no nonzero voxels")
    # FNIT's mri_mask -bb 3 equivalent uses the last nonzero + 3 as exclusive stop.
    box = tuple(slice(max(0, lo - 3), hi + 3)
                for lo, hi in zip(positions[:6:2], positions[1:6:2]))
    shift = np.eye(4)
    shift[:3, 3] = [s.start for s in box]
    affine = orig.affine @ shift
    crop = nib.Nifti1Image(data[box].contiguous().cpu().numpy(), affine)
    crop.set_sform(affine, code=1)
    crop.set_qform(affine, code=1)
    crop.header.set_xyzt_units("mm")
    directory = subject / "mri/transforms/synthmorph.1.0mm.1.0mm"
    directory.mkdir(parents=True, exist_ok=True)
    nib.save(crop, str(directory / "invol.crop.nii.gz"))
    cropped = assets / TEMPLATE_DIR / "mni152.1.0mm.cropped.nii.gz"
    full = assets / TEMPLATE_DIR / "mni152.1.0mm.nii.gz"
    model = SynthMorph(weights=weights, device=device, model="affine", extent=256,
                       configure_precision=False)
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        transform = model(crop, cropped, transform_only=True, precision_report=forwards).transform
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    transform.save(str(directory / "aff.lta"))
    matrix = np.linalg.inv(orig.affine) @ np.linalg.inv(transform.matrix) @ nib.load(str(full)).affine
    matrix[3] = (0, 0, 0, 1)
    path_lta = directory / "reg.targ_to_invol.lta"
    write_mni_voxel_lta(path_lta, matrix, full, path)
    return path_lta


def _slices(shape, start, extent):
    """Intersect a possibly padded crop with the native volume."""
    axes = [(max(0, int(a)), min(n, int(a) + extent)) for a, n in zip(start, shape)]
    if any(lo >= hi for lo, hi in axes):
        raise ValueError("Prior crop is outside the image")
    return (tuple(slice(lo, hi) for lo, hi in axes),
            tuple(slice(lo - int(a), hi - int(a)) for (lo, hi), a in zip(axes, start)))


def _segment(image, native, prior, lta, model, model_path, forwards, *, side=None):
    """Run FNIT sclimbic on a GPU crop. Return labels and native target slices."""
    if side is None:
        extent, fov, kind, labels = 144, 144, "vsinus", [k for k, _ in VSINUS_ROWS]
    else:
        extent, fov, kind, labels = 80, 72, "mca", [0, 6101 if side == "lh" else 6102]
    field = _resample_prior(nib.load(str(prior)), native, lta, image.device)
    start = _crop_start(field, extent, kind)
    target, inside = _slices(image.shape, start, extent)
    crop = image.new_zeros((extent,) * 3)
    crop[inside] = image[target]
    if side == "rh":
        crop = crop.flip(0)
    nonzero = crop[crop != 0]
    if not nonzero.numel():
        raise ValueError(f"Empty {kind} crop")
    low, high = crop.min(), torch.quantile(nonzero, 0.999)
    if not (high > low):
        raise ValueError(f"No intensity variation in {kind} crop")
    native_axes = nib.orientations.io_orientation(native.affine)
    ras_axes = nib.orientations.axcodes2ornt(("R", "A", "S"))
    ras = _orient(((crop - low) / (high - low)).clamp_(0, 1),
                  nib.orientations.ornt_transform(native_axes, ras_axes))
    fitted, offset = _fit_shape(ras, fov)
    record_network_forward(model, fitted, forwards, model=str(model_path))
    posterior, box = _cleanup(model(fitted[None, None])[0])
    if posterior.shape[0] != len(labels):
        raise ValueError("Label count and network channels disagree")
    lut = torch.tensor(labels, dtype=torch.int32, device=image.device)
    # Both crops are cubic with extent >= fov. _fit_shape only crops here.
    result = torch.zeros_like(ras, dtype=torch.int32)
    region, _ = _slices(ras.shape, offset, fov)
    result[region][box] = lut[posterior.argmax(0)]
    seg = _orient(result, nib.orientations.ornt_transform(ras_axes, native_axes))
    if side == "rh":
        seg = seg.flip(0)
    return target, seg[inside]


def _save(path, labels, source):
    header = source.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.MGHImage(labels.float().cpu().numpy(), None, header=header), str(path))
    return path


def _vsinus_stats(path, labels, image, native, talairach):
    """Reduce only nonzero voxels in the retained sinus crop, then copy a 5x5 table."""
    keep = labels > 0
    values = image[keep].double()
    ids = labels[keep].long()
    rows = VSINUS_ROWS[1:]
    keys = torch.tensor([k for k, _ in rows], device=image.device)
    group = torch.searchsorted(keys, ids)
    count = torch.bincount(group, minlength=len(rows))
    empty = values.new_zeros(len(rows))
    mean = empty.scatter_add(0, group, values) / count.clamp_min(1)
    variance = empty.scatter_add(0, group, (values - mean[group]).square()) / (count - 1).clamp_min(1)
    lo = empty.scatter_reduce(0, group, values, "amin", include_self=False)
    hi = empty.scatter_reduce(0, group, values, "amax", include_self=False)
    tab = torch.stack((count, mean, variance.sqrt(), lo, hi), dim=1).tolist()
    present = [(row, v) for row, v in zip(rows, tab) if v[0]]
    volume = abs(np.linalg.det(native.affine[:3, :3]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        stream.write("# Venous sinus segmentation statistics\n")
        if talairach.is_file():
            etiv = _etiv_from_lta(talairach)
            stream.write("# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total "
                         f"Intracranial Volume, {etiv:.6f}, mm^3\n")
        stream.write(f"# VoxelVolume_mm3 {volume:g}\n# NRows {len(present)}\n# NTableCols 10\n")
        stream.write("# ColHeaders  Index SegId NVoxels Volume_mm3 StructName Mean StdDev Min Max Range\n")
        for index, ((label, name), (n, mean, std, low, high)) in enumerate(present, 1):
            stream.write(f"{index:3} {label:5} {int(n):9} {n*volume:10.1f} {name:30} "
                         f"{mean:9.4f} {std:9.4f} {low:9.4f} {high:9.4f} {high-low:9.4f}\n")


@torch.inference_mode()
def run_mni_aux_chain(subject_dir, weights_dir, assets_dir, *, device="cuda:0", threads=4):
    """Produce MNI affine, bilateral MCA/dura and cortical-masked sinus labels on CUDA."""
    subject, weights, assets = map(Path, (subject_dir, weights_dir, assets_dir))
    mri = subject / "mri"
    validate_mni_aux_assets(weights, assets)
    forwards = []
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            lta = _affine(subject, weights, assets, device, forwards)
            matrix = _lta_matrix(lta)
            native, data = _load(mri / "nu.mgz", device)
            if not np.allclose(np.linalg.norm(native.affine[:3, :3], axis=0), 1, atol=1e-2):
                raise ValueError("Expected a 1 mm conformed input")
            image = data.float()
            labels = torch.zeros_like(image, dtype=torch.int32)
            mca_path = weights / MCA_MODEL
            model = LimbicUNet.from_h5(mca_path).to(device).eval()
            for side in ("lh", "rh"):
                prior = assets / "average" / f"mca-dura.prior.warp.mni152.1.0mm.{side}.nii.gz"
                box, seg = _segment(image, native, prior, matrix, model, mca_path, forwards, side=side)
                labels[box] += seg
            mca = _save(mri / "mca-dura.mgz", labels, native)
            vs_path = weights / VSINUS_MODEL
            model = LimbicUNet.from_h5(vs_path).to(device).eval()
            prior = assets / "average/vsinus.no-sp.prior.mni152.1.0mm.mgz"
            box, seg = _segment(image, native, prior, matrix, model, vs_path, forwards)
            ctx = _load(mri / "synthseg.rca.mgz", device, native)[1][box]
            seg.masked_fill_((ctx == 3) | (ctx == 42), 0)
            labels.zero_()
            labels[box] = seg
            sinus = _save(mri / "vsinus.mgz", labels, native)
            _vsinus_stats(subject / "stats/vsinus.stats", seg, image[box], native,
                          mri / "transforms/talairach.xfm.lta")
    finally:
        torch.set_num_threads(old_threads)
    return {"lta": lta, "mca_dura": mca, "vsinus": sinus,
            "runtime": {"device": str(device), "auxiliary_forwards": forwards}}


@torch.inference_mode()
def run_finalsurfs(subject_dir, *, device="cuda:0"):
    """Apply the five ordered mask/edit operations on one device before saving."""
    mri = Path(subject_dir) / "mri"
    source = mri / "brain.mgz"
    native, brain = _load(source, device)

    def volume(name):
        return _load(mri / f"{name}.mgz", device, native)[1]

    brain = mask_tensor(brain, volume("brainmask"), threshold=5)
    for name in ("mca-dura", "vsinus"):
        brain = mask_tensor(brain, volume(name), invert=True, outside_value=1)
    ento = volume("entowm").int()
    brain.masked_fill_((ento == 3201) | (ento == 4201), 255)
    junction = amygdala_cortex_junction_gpu(volume("aseg.presurf").int())
    brain.masked_fill_((junction == 7030) | (junction == 7031), 255)
    output = mri / "brain.finalsurfs.mgz"
    save_same_dtype_mgh(source, output, brain.cpu().numpy())
    shutil.copyfile(output, mri / "brain.finalsurfs.manedit.mgz")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject_dir", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    print(run_mni_aux_chain(args.subject_dir, args.weights, args.assets,
                            device=args.device, threads=args.threads))
    print(run_finalsurfs(args.subject_dir, device=args.device))
