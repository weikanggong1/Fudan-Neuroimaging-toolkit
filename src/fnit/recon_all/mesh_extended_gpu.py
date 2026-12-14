"""Pinned anatomy, registration and atlas resources for the extended mesh profile."""
from pathlib import Path
from time import perf_counter

import torch

from fnit.weights import download_file, WEIGHT_FILES
from .assets import ASSET_FILES, download_asset

WEIGHTS = ("synthstrip.1.pt", "synthmorph.affine.2.h5", "synthmorph.deform.3.h5",
           "entowm.fsm31.t1.nstd00-30.nstd21-108.h5", "entowm.ctab",
           "mca-dura.both-lh.nstd21.fhs.h5", "mca-dura.ctab",
           "vsinus.no-sp.m.all.nstd10-070.h5")
ATLAS = tuple(k for k in ASSET_FILES if k.startswith((
    "subjects/fsaverage/", "average/mni_icbm152_nlin_asym_09c/reg-targets/",
    "average/mca-dura.prior.", "average/vsinus.", "average/colortable_",
    "average/mni305.cor.stripped.", "average/lh.folding.", "average/rh.folding.",
    "average/lh.DKaparc.", "average/rh.DKaparc.",
    "average/lh.DKT", "average/rh.DKT", "average/lh.CD", "average/rh.CD",
    "lib/bem/ic4.tri", "lib/bem/ic7.tri")) or k in (
        "average/RB_all_2020-01-02.gca",
        "ASegStatsLUT.txt", "WMParcStatsLUT.txt", "FreeSurferColorLUT.txt", "SubCorticalMassLUT.txt"))


def extended_assets(weights_dir, *, download=False):
    """Default to offline verification against FNIT's existing SHA-256 catalogue."""
    root = Path(weights_dir)

    def verify(k):
        if k in WEIGHTS:
            download_file(k, root, verify_only=not download)
            return k, WEIGHT_FILES[k][2]
        download_asset(k, root, verify_only=not download)
        return k, ASSET_FILES[k][1]

    names = (*WEIGHTS, *ATLAS)
    # SHA-256 releases the GIL for our 8 MiB blocks. Do not cache verification
    # across subjects or race downloads that may extract from the same archive.
    workers = min(4, torch.get_num_threads())
    if download or workers == 1:
        return dict(map(verify, names))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(verify, names))


def run_auxiliary(root, weights, device):
    """Run FNIT's MNI152, dura, sinus, entorhinal WM and surface-mask stages."""
    from .sclimbic import mri_entowm_seg
    from .mesh_aux_gpu import run_mni_aux_chain, run_finalsurfs
    from .mni_nonlinear_chain import run_mni_nonlinear_chain

    mri = root / "mri"
    threads = torch.get_num_threads()
    target = str(device)
    seconds = {}
    def stage(name, function, *args, **kwargs):
        torch.cuda.synchronize(device)
        tick = perf_counter()
        result = function(*args, **kwargs)
        torch.cuda.synchronize(device)
        seconds[name] = perf_counter() - tick
        if name == "mni_nonlinear":
            seconds["nonlinear_substeps"] = result["timings_seconds"]
            seconds["inverse_substeps"] = result["postprocess"]["inverse"]["timings_seconds"]

    try:
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            stage("entowm", mri_entowm_seg, mri/"nu.mgz", mri/"entowm.mgz", weights,
                  device=target, stats_path=root/"stats/entowm.stats",
                  talairach_lta=mri/"transforms/talairach.xfm.lta")
            stage("mni_affine_mca_vsinus", run_mni_aux_chain, root, weights, weights,
                  device=target, threads=min(4, threads))
        stage("finalsurfs", run_finalsurfs, root, device=target)
        torch.cuda.empty_cache()
        stage("mni_nonlinear", run_mni_nonlinear_chain, root, weights, weights,
              device=target, threads=min(4, threads), postprocess_backend="gpu", cuda_splat=True,
              parallel_write=True)
    finally:
        torch.set_num_threads(threads)
    return seconds


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights_dir", type=Path)
    parser.add_argument("--download", action="store_true", help="Install missing verified assets")
    print(extended_assets(**vars(parser.parse_args())))
