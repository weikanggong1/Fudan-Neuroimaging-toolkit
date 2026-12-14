"""Surface-based voxel labels on CUDA. See surf2volseg_{fix,cortex}_python.py."""
import nibabel as nib
import torch

from .mesh_wm_labels_gpu import closest, voxel_tkr, side_faces
from .surface_thickness_gpu import _normals


def fix_presurf(presurf, ribbon, white, pial, cortex_masks, *, with_hypos):
    """Cortex markers may differ from nonzero IDs of the selected atlas."""
    cortex = (presurf == 3) | (presurf == 42)
    wm = (presurf == 2) | (presurf == 41)
    cerebellum = (presurf == 8) | (presurf == 47)
    gm = (ribbon == 3) | (ribbon == 42)
    tissue = torch.where((cortex & ~gm) | (wm & gm) | (cerebellum & (ribbon > 0)),
                         ribbon.int(), presurf)
    ambiguous = ((presurf == 0) & (ribbon > 0)) | (wm & (ribbon == 0))
    pts = torch.nonzero(ambiguous)
    all_vertices = torch.cat([white[0], pial[0], white[1], pial[1]])
    all_labels = torch.cat([cortex_masks[0], cortex_masks[0], cortex_masks[1], cortex_masks[1]])
    _, hit = closest(voxel_tkr(pts), all_vertices)
    assign = pts[(hit >= 0) & (all_labels[hit] > 0)]
    tissue[tuple(assign.T)] = ribbon[tuple(assign.T)].int()
    if with_hypos:
        from .mesh_hypos_gpu import correct_hypos
        tissue = correct_hypos(tissue, presurf, ribbon)
    return tissue, {"nearest_marker_queries": len(pts), "marker_positive": len(assign)}


def label_cortex(tissue, white, pial, faces, annotations, *, cortex_masks=None, bases=(1000, 2000)):
    """Project one atlas with either shared or independent hemisphere connectivity."""
    combined = tissue.clone()
    report = {}
    for i, code in enumerate((3, 42)):
        voxels = torch.nonzero(tissue == code)
        tkr = voxel_tkr(voxels)
        region = annotations[i]
        triangles = side_faces(faces, i)
        allowed = torch.where(region > 0 if cortex_masks is None else cortex_masks[i])[0]
        dw, iw = closest(tkr, white[i], -_normals(white[i], triangles), allowed)
        dp, ip = closest(tkr, pial[i], _normals(pial[i], triangles), allowed)
        nearest = torch.where(dp < dw, ip, iw)
        base = bases[i]
        combined[tuple(voxels.T)] = torch.where(nearest >= 0, region[nearest].clamp_min(0) + base, 0).int()
        report[str(base)] = {"cortex": len(voxels), "unassigned": int((nearest < 0).sum())}
    return combined, report


def finish_labels(root, image, presurf, ribbon, white, pial, faces, annotations, *, with_hypos=False,
                  cortex_masks=None):
    mri = root / "mri"
    markers = annotations if cortex_masks is None else cortex_masks
    tissue, report = fix_presurf(presurf, ribbon, white, pial, markers, with_hypos=with_hypos)
    combined, details = label_cortex(tissue, white, pial, faces, annotations, cortex_masks=cortex_masks)
    report.update(details)
    for name, values in (("aseg", tissue), ("aparc+aseg", combined)):
        nib.save(nib.MGHImage(values.cpu().numpy(), image.affine), mri / (name + ".mgz"))
    return report, combined
