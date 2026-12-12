"""Surface-based voxel labels on CUDA. See surf2volseg_{fix,cortex}_python.py."""
import nibabel as nib
import torch

from .mesh_wm_labels_gpu import closest, voxel_tkr
from .surface_thickness_gpu import _normals


def finish_labels(root, image, presurf, ribbon, white, pial, faces, annotations, *, with_hypos=False):
    mri = root / "mri"
    cortex = (presurf == 3) | (presurf == 42)
    wm = (presurf == 2) | (presurf == 41)
    cerebellum = (presurf == 8) | (presurf == 47)
    gm = (ribbon == 3) | (ribbon == 42)
    tissue = torch.where((cortex & ~gm) | (wm & gm) | (cerebellum & (ribbon > 0)),
                         ribbon.int(), presurf)
    ambiguous = ((presurf == 0) & (ribbon > 0)) | (wm & (ribbon == 0))
    pts = torch.nonzero(ambiguous)
    all_vertices = torch.cat([white[0], pial[0], white[1], pial[1]])
    all_labels = torch.cat([annotations[0], annotations[0], annotations[1], annotations[1]])
    _, hit = closest(voxel_tkr(pts), all_vertices)
    assign = pts[(hit >= 0) & (all_labels[hit] > 0)]
    tissue[tuple(assign.T)] = ribbon[tuple(assign.T)].int()
    if with_hypos:
        from .mesh_hypos_gpu import correct_hypos
        tissue = correct_hypos(tissue, presurf, ribbon)
    combined = tissue.clone()
    report = {"nearest_marker_queries": len(pts), "marker_positive": len(assign)}
    for i, code in enumerate((3, 42)):
        voxels = torch.nonzero(tissue == code)
        tkr = voxel_tkr(voxels)
        region = annotations[i]
        allowed = torch.where(region > 0)[0]
        dw, iw = closest(tkr, white[i], -_normals(white[i], faces), allowed)
        dp, ip = closest(tkr, pial[i], _normals(pial[i], faces), allowed)
        nearest = torch.where(dp < dw, ip, iw)
        base = (1+i) * 1000
        combined[tuple(voxels.T)] = torch.where(nearest >= 0, region[nearest] + base, 0).int()
        report[str(base)] = {"cortex": len(voxels), "unassigned": int((nearest < 0).sum())}
    for name, values in (("aseg", tissue), ("aparc+aseg", combined)):
        nib.save(nib.MGHImage(values.cpu().numpy(), image.affine), mri / (name + ".mgz"))
    return report, combined
