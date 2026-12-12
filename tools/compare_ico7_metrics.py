"""Compare FNIT's CUDA ico7 maps with its existing file APIs on one real hemisphere."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import nibabel.freesurfer.io as fs
import numpy as np
import torch

from fnit.recon_all.surface_thickness_gpu import thickness_map
from fnit.recon_all.surface_area_gpu import area_map, mid_area_map
from fnit.recon_all.surface_curvature_gpu import curvature_map
from fnit.recon_all.surface_roi_gpu import vertex_volume_map
from fnit.recon_all.anatomical_stats_rows import anatomical_stats_rows


def compare(subject, hemi, output, device):
    output.mkdir(exist_ok=False, parents=True)
    white, pial = [subject / "surf" / f"{hemi}.{key}" for key in ("white", "pial")]
    label = subject / "label" / f"{hemi}.cortex.label"
    annot = subject / "label" / f"{hemi}.aparc.annot"
    differences = {}
    for key, func, args in (
        ("thickness", thickness_map, (white, pial)),
        ("area", area_map, (white,)), ("area.pial", area_map, (pial,)),
        ("area.mid", mid_area_map, (output / "area", output / "area.pial")),
        ("curv", curvature_map, (white,)), ("curv.pial", curvature_map, (pial,)),
        ("volume", vertex_volume_map, (white, pial, label)),
    ):
        torch.cuda.synchronize(device)
        start = perf_counter()
        func(*args, output / key, device=device)
        torch.cuda.synchronize(device)
        seconds = perf_counter() - start
        old = fs.read_morph_data(str(output / key)).astype(float)
        new = fs.read_morph_data(str(subject / "surf" / f"{hemi}.{key}")).astype(float)
        if new.shape != old.shape or not np.isfinite(new).all() or not np.isfinite(old).all():
            raise ValueError(f"{key}: invalid shape or values")
        diff = abs(new - old)
        differences[key] = dict(seconds=seconds, count=len(old), mae=float(diff.mean()),
                                max_abs=float(diff.max()), n_diff=int(np.count_nonzero(diff)))
        print(key, differences[key], flush=True)
    old_rows = anatomical_stats_rows(white, pial, white, output / "area", output / "thickness",
                                     annot, label, device=device)
    (output / "aparc.stats").write_text("\n".join(old_rows) + "\n")
    measured = (subject / "stats" / f"{hemi}.aparc.stats").read_text().splitlines()
    new_rows = [line for line in measured if line.strip() and not line.startswith("#")]

    def table(rows):
        return {r[0]: np.asarray(r[1:], dtype=float) for r in map(str.split, rows)}

    old, new = table(old_rows), table(new_rows)
    if set(old) != set(new):
        raise ValueError(f"regions differ: {set(old)^set(new)}")
    delta = np.stack([abs(new[k] - old[k]) for k in old])
    differences["stats"] = {"regions": len(old), "max_abs_by_column": delta.max(0).tolist()}
    (output / "comparison.json").write_text(json.dumps(differences, indent=2, allow_nan=False) + "\n")
    print("stats", differences["stats"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", type=Path)
    parser.add_argument("hemi", choices=("lh", "rh"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    compare(**vars(parser.parse_args()))
