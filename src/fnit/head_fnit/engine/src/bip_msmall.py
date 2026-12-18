"""HEAD MSMAll registration. Production uses only FNIT, PyTorch and nibabel."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F
from bip_msmall_runtime import configure, sha, solve, write, msm
from func_surface import geometry, gifti
from func import check, D


def prepare_sulc(anat, func, templates, directory):
    directory.mkdir(exist_ok=True, parents=True)
    entries = {}
    for h in "LR":
        side = h.lower() + "h"
        mesh = anat / "recon/surf"
        candidate, faces = geometry(mesh / f"{side}.sphere")
        initial, initial_faces = geometry(func / f"surface/native/{h}.sphere.fsLR.surf.gii")
        check(torch.equal(faces, initial_faces) and candidate.shape == initial.shape,
              f"{h}: initial FS bridge and native sphere differ")
        sulc = -np.asarray(nb.freesurfer.read_morph_data(str(mesh / f"{side}.sulc")), dtype=np.float32)
        check(sulc.shape == (len(initial),) and np.isfinite(sulc).all(), f"{h}: invalid sulcal depth")
        # Workbench surface-affine-regression fits all four columns before radius normalization.
        design = F.pad(candidate, (0,1), value=1.)
        matrix = torch.eye(4, dtype=torch.float64, device=D)
        matrix[:3] = torch.linalg.lstsq(design, initial, driver="gels").solution.T
        check(torch.det(matrix[:3,:3]) > 0, "Spherical orientation was reversed")
        rotated = (design @ matrix[:3].T).float().double()
        rotated = 100*F.normalize(rotated, dim=1)
        atlas = templates / "standard_mesh_atlases"
        entries[h] = obj = msm.MSMSulcInputs(
            directory/f"{h}.sphere.native.surf.gii", directory/f"{h}.sphere_rot.surf.gii",
            directory/f"{h}.sulc.native.shape.gii",
            atlas/f"fsaverage.{h}_LR.spherical_std.164k_fs_LR.surf.gii",
            atlas/f"{h}.refsulc.164k_fs_LR.shape.gii", directory/f"{h}.sphere_rot.mat")
        np.savetxt(obj.affine, matrix.cpu().numpy(), fmt="%.14g")
        gifti(obj.native_sphere, candidate, h, faces=faces)
        gifti(obj.rotated_sphere, rotated, h, faces=faces)
        gifti(obj.native_sulc, torch.as_tensor(sulc, device=D), h)
    return entries


def register(directory, kind, entries, config):
    directory.mkdir(parents=True, exist_ok=True)
    data = {h:{k:str(v) if v is not None else None for k,v in asdict(entry).items()}
            for h,entry in entries.items()}
    hashes = {str(path):sha(path) for paths in data.values() for path in paths.values() if path}
    hashes[str(config)] = sha(config)
    write(directory/"inputs.json", dict(kind=kind, config=str(config), inputs=data, hashes=hashes))
    start = time.perf_counter()
    print("Registering", directory.name, flush=True)
    paths = solve(kind, entries, directory/"solver", config)
    torch.cuda.synchronize()
    report = json.loads((directory/"solver/registration_report.json").read_text())
    result = dict(wall_seconds=time.perf_counter()-start, 
                  folds={h:report[h]["folded_output_faces"] for h in "LR"},
                  peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9)
    write(directory/"timer.json",result)
    print(directory.name,result,flush=True)
    return paths


def sulc_paths(out):
    return {h: out/f"MSMSulc/solver/{h}.sphere.MSMSulc.native.surf.gii" for h in "LR"}


@torch.no_grad()
def run(anat, func, assets, out, stage="all", modes="CA_CAT"):
    start = time.perf_counter()
    env = configure()
    anat,func,assets,out = [Path(path).resolve() for path in (anat,func,assets,out)]
    out.mkdir(parents=True,exist_ok=True)
    hcp = assets/"hcppipelines"
    templates = hcp/"global/templates"
    write(out/f"environment_{stage}.json",env)
    if stage in ("all","sulc"):
        prepared = prepare_sulc(anat,func,templates,out/"MSMSulc/prep")
        register(out/"MSMSulc","msmsulc",prepared,hcp/"MSMConfig/MSMSulcStrainFinalconf")
    if stage in ("all","msmall"):
        from bip_msmall_features import pipeline
        pipeline(anat,func,assets,out,modes,register,sulc_paths(out))
    torch.cuda.synchronize()
    stats = dict(stage=stage, wall_seconds=time.perf_counter()-start,
                 peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                 peak_reserved_gb=torch.cuda.max_memory_reserved()/1e9)
    write(out/f"run_{stage}.json",stats)
    print(stats,flush=True)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("anat","func","assets","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--stage",choices=("all","sulc","msmall"),default="all")
    p.add_argument("--modes",choices=("CA_CAT","C_C"),default="CA_CAT")
    run(**vars(p.parse_args()))
