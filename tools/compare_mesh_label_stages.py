"""Offline regression on the subject's own meshes against original FNIT implementations."""
from argparse import ArgumentParser
from pathlib import Path
import json
import time

import nibabel as nib
import numpy as np

from fnit.recon_all.volmask_python import ribbon_arrays
from fnit.recon_all.surf2volseg_fix_python import fix_presurf_with_ribbon
from fnit.recon_all.surf2volseg_wm_python import label_wm_voxels
from fnit.recon_all.surf2volseg_cortex_python import label_cortex_voxels
from fnit.recon_all.mri_cc_python import segment_callosum


def compare(root):
    def read(name):
        return np.asarray(nib.load(root / "mri" / (name + ".mgz")).dataobj).astype(np.int32)

    report = {}
    orig = nib.load(root / "mri/orig.mgz")
    tkr = orig.header.get_vox2ras_tkr()
    surfaces, marked, cortex, white = {}, [], {}, {}
    for h in ("lh", "rh"):
        pair = {k: nib.freesurfer.read_geometry(root / "surf" / f"{h}.{k}") for k in ("white", "pial")}
        surfaces[h] = pair
        labels = nib.freesurfer.read_annot(root / "label" / f"{h}.aparc.annot")[0]
        ids = nib.freesurfer.read_label(root / "label" / f"{h}.cortex.label")
        keep = np.zeros(len(labels), dtype=bool)
        keep[ids] = True
        for surf in pair.values():
            marked.append((surf[0], keep))
        cortex[h] = (*pair["white"], *pair["pial"], ids, labels)
        white[h] = (*pair["white"], ids, labels)

    def check(key, function, *args):
        start = time.perf_counter()
        value = function(*args)
        duration = time.perf_counter() - start
        images = value if isinstance(value, tuple) else (value,)
        names = key if isinstance(key, tuple) else (key,)
        differences = {k: int(np.count_nonzero(x != read(k))) for k, x in zip(names, images)}
        report[names[0]] = {"cpu_seconds": duration, "different_voxels": differences}
        print(names[0], report[names[0]], flush=True)

    check(("ribbon", "lh.ribbon", "rh.ribbon"), ribbon_arrays, orig.shape, tkr, surfaces)
    check("aseg", fix_presurf_with_ribbon, read("aseg.presurf"), read("ribbon"), tkr, marked)
    check("aparc+aseg", label_cortex_voxels, read("aseg"), tkr, cortex)
    check("wmparc", label_wm_voxels, read("aparc+aseg"), tkr, white)
    check("aseg.presurf", lambda x, y: segment_callosum(x, y)[0], read("synthseg.rca"), read("orig"))
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("subject", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.subject), indent=2) + "\n")
