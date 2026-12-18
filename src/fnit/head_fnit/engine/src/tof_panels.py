"""Intracranial TOF projection and slice review, without external display tools."""
from pathlib import Path

import nibabel as nb
import numpy as np

from qc_gallery import _grid, _finish, _display, _line, BLUE, GOLD


def _canonical(data, image):
    obj = nb.as_closest_canonical(nb.Nifti1Image(data, image.affine))
    return np.asarray(obj.dataobj), obj.header.get_zooms()[:3]


def native_mips(folder, mov, raw, support, segment):
    base, mm = _canonical(np.where(support, raw, 0), mov)
    mask, _ = _canonical(segment, mov)
    fig, axes = _grid(2, 3, "3D TOF    /    Intracranial projections",
                      "Native resolution    ·    Amber = vessel candidates    ·    Axial and coronal image left = subject left")
    for col, (axis, label) in enumerate(((2,"Axial"),(1,"Coronal"),(0,"Sagittal"))):
        i, j = (n for n in range(3) if n != axis)
        projection = base.max(axis)
        ratio = mm[j]/mm[i]
        high = np.percentile(projection, 99.9)
        for row in (0,1):
            _display(axes[row,col], projection, label if not row else "Candidate overlay",
                     limits=(0,high), aspect=ratio)
        selected = mask.any(axis=axis).T
        rgba = np.zeros(selected.shape+(4,))
        rgba[selected] = [1.,.58,.1,.74]
        axes[1,col].imshow(rgba,origin="lower",interpolation="nearest",aspect=ratio)
    _finish(fig, Path(folder)/"mip.png")


def slices(path, reference, inside, mapped, standard):
    brain = np.asarray(inside.dataobj)>0
    anatomy, mm = _canonical(np.where(brain,reference.get_fdata(dtype=np.float32),0),reference)
    tof, _ = _canonical(np.where(brain,mapped["angio"],0),reference)
    vessel = _canonical(mapped["desc-vessels_mask"],reference)[0] > 0
    coverage = _canonical((brain & (mapped["desc-coverage_mask"]>0)).astype(np.uint8),reference)[0] > 0
    present = np.flatnonzero(vessel.any(axis=(0,1)))
    if len(present)<4:
        raise ValueError("Insufficient vascular extent. Check TOF geometry and coverage.")
    levels = [.18,.36,.53,.72] if standard else [.20,.38,.55,.78]
    delta = 3 if standard else 2
    label = "MNI152    /    1 mm" if standard else "T1w alignment"
    fig, axes = _grid(2,4,"3D TOF    /    "+label,
                      f"Subject left on left   ·   Cyan = covered brain   ·   Amber = vessels   ·   Bottom row = {2*delta+1} slice maximum")
    for j,z in enumerate(np.quantile(present,levels).astype(int)):
        title = f"z = {z-72} mm" if standard else f"Axial index {z}"
        slab = slice(max(0,z-delta),z+delta+1)
        _display(axes[0,j],anatomy[:,:,z],title,aspect=mm[1]/mm[0])
        _line(axes[0,j],coverage[:,:,z],BLUE)
        _line(axes[0,j],vessel[:,:,z],GOLD)
        _display(axes[1,j],tof[:,:,slab].max(2),"TOF projection",aspect=mm[1]/mm[0])
        _line(axes[1,j],vessel[:,:,slab].any(2),GOLD)
    _finish(fig,path)

