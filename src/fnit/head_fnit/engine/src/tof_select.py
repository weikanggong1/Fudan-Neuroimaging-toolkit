"""TOF selection in the original BIDS tree, before canonical visit staging."""
import re

import nibabel as nb
import numpy as np


def select_tof(root, subject, session, pick=None, *, auto=False):
    from bids_visit import entities, geometry, images, inherited, visit_path
    directory, visit = visit_path(root, subject, session)
    meta = inherited(root)
    accepted, rejected, quality = [], {}, {}
    for path in images(directory / "anat", "angio", subject,
                       None if directory.name == subject else visit):
        tags = entities(path)
        if pick and pick not in (tags.get("run"), path.name):
            continue
        try:
            data = meta(path)
            identity = " ".join([tags.get("acq",""), tags.get("rec",""), tags.get("desc","")] +
                                [str(data.get(key, "")) for key in
                                 ("SequenceName", "SeriesDescription", "ProtocolName",
                                  "PulseSequenceDetails", "PulseSequenceType", "AngioFlag",
                                  "DerivationDescription", "ImageType")]).lower()
            image_type = data.get("ImageType", [])
            if isinstance(image_type, str):
                image_type = re.split(r"[\\ ,]+", image_type)
            tokens = {str(t).upper() for t in image_type}
            if (tags.get("part", "mag") != "mag" or
                    tokens.intersection({"DERIVED", "MIP", "MINIP", "P", "PHASE", "IMAGINARY", "REAL"}) or
                    re.search(r"mip|venogram|phase.?contrast|mrv|localizer|scout|cropped|投影|"
                              r"maximum.intensity|(?<![a-z])(?:mpr|vr|proj(?:ection)?|phase|derived|2d)(?![a-z])", identity)):
                raise ValueError("Not source arterial magnitude")
            if not re.search(r"tof|time[ _-]*of[ _-]*flight", identity):
                raise ValueError("Unconfirmed TOF contrast")
            if str(data.get("MRAcquisitionType", "3D")).upper() != "3D":
                raise ValueError("Not a 3D acquisition")
            im = geometry(path)
            mm = im.header.get_zooms()[:3]
            if (min(im.shape) < 8 or im.header.get_xyzt_units()[0] not in ("mm", "unknown")
                    or not np.allclose(nb.affines.voxel_sizes(im.affine), mm, rtol=1e-3)
                    or not np.allclose((im.affine[:3, :3] / mm).T @
                                       (im.affine[:3, :3] / mm), np.eye(3), atol=1e-3)):
                raise ValueError("Check extent, spatial units or non-orthogonal axes")
            accepted.append(path)
            quality[path] = (min(im.shape * np.asarray(mm)), -np.prod(mm), np.prod(im.shape))
        except (OSError, ValueError, TypeError, nb.filebasedimages.ImageFileError) as exc:
            rejected[path.name] = str(exc)
    result = dict(session=visit, rejected=rejected, eligible=[p.name for p in accepted])
    if len(accepted) == 1:
        return dict(result, source=str(accepted[0]), status="selected")
    if len(accepted)>1:
        if auto and not pick:
            return dict(result, source=str(max(accepted, key=quality.get)), status="selected")
        raise ValueError("Multiple TOF series. Use --pick mra=FILE to resolve the ambiguity.")
    if pick:
        raise ValueError(f"MRA selection did not resolve to a unique source: {result}")
    return dict(result, status="skipped",
                reason="No eligible 3D TOF source" if rejected else "No BIDS angio acquisition")

