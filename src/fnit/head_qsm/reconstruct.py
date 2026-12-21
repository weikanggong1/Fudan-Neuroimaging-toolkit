"""Run FNIT susceptibility reconstruction from calibrated GRE magnitude and phase."""
import argparse
import json
import time
from pathlib import Path

import nibabel as nb
import numpy as np
import torch

from .field import _components, _estimate
from .dipole import vsharp, ilsqr
from .units import digest, sidecar


def check_vendor(echoes):
    makers = [str(e.get("Manufacturer") or "").strip().lower() for e in echoes]
    if any("uih" in m or "united imaging" in m or "联影" in m for m in makers):
        raise ValueError("UIH requires a verified scanner map")
    if not all(makers) or len(set(makers)) != 1:
        raise ValueError("Confirm a single non-UIH manufacturer")


def acquisition(meta, affine):
    """Validate the sign convention and B0 in image-axis coordinates."""
    if meta.get("Units", meta.get("PhaseUnits")) != "rad" or meta.get("PhaseUnits", "rad") != "rad":
        raise ValueError("Use calibrated phase in radians")
    sign = meta.get("QSMPhaseSign")
    if sign not in (-1, 1) or isinstance(sign, bool):
        raise ValueError("Confirm QSMPhaseSign +1/-1 before inversion")
    readout = meta.get("QSMReadout")
    if readout not in ("monopolar", "bipolar-corrected"):
        raise ValueError("Confirm QSMReadout, correct bipolar offsets first")
    kinds = meta.get("ImageType") or []
    if isinstance(kinds, str):
        kinds = kinds.replace(",", "\\").split("\\")
    if meta.get("PhaseHighPassFiltered") or any(str(v).strip().upper() in
           {"SWI","LOCALP","DELTAP","MINIP","FILTERED"} for v in kinds):
        raise ValueError("QSM requires unfiltered GRE phase")
    strength = float(meta["MagneticFieldStrength"])
    freq = float(meta.get("ImagingFrequency", strength*42.57747892))
    if not (0.1 < strength < 15 and .95 < freq / (42.57747892 * strength) < 1.05):
        raise ValueError("Check proton frequency in MHz and field in T")
    spacing = nb.affines.voxel_sizes(affine)
    axes = affine[:3, :3] / spacing
    if not np.allclose(axes.T@axes, np.eye(3), atol=.001):
        raise ValueError("QSM requires an orthogonal grid")
    direction = np.asarray(meta.get("QSMB0Direction", axes[2]), dtype=float)
    if direction.shape != (3,) or not np.isclose(np.linalg.norm(direction), 1., atol=.001):
        raise ValueError("Expected a unit B0 direction in voxel axes")
    return dict(frequency_hz=freq*1.e6, phase_sign=int(sign), readout=readout,
                voxel_mm=tuple(map(float,spacing)), b0_direction=tuple(map(float,direction)))


@torch.no_grad()
def reconstruct(magnitude, phase_rad, mask, echo_times_s, *, voxel_mm, b0_direction,
                frequency_hz, phase_sign, readout, ge_three_echo=False):
    """Tensor interface. Return maps in ppb and an audit record."""
    def clock():
        if magnitude.is_cuda:
            torch.cuda.synchronize(magnitude.device)
        return time.perf_counter()
    t0 = clock()
    total, reliable, field, coarse = _estimate(
        magnitude, phase_rad, mask, echo_times_s, voxel_mm, frequency_hz, phase_sign,
        readout, ge_three_echo)
    t1 = clock()
    local, valid, bg = vsharp(total, coarse, voxel_mm)
    if (len(echo_times_s) == 2 or ge_three_echo) and mask.shape[0]*mask.shape[1] >= 300:
        valid = _components(valid & reliable, 200, 20 if ge_three_echo else 30) & valid
    else:
        valid = valid & reliable
    if valid.sum() < max(100, .2*int(mask.sum())):
        raise ValueError("Insufficient phase-reliable coverage, check unfiltered phase and grid")
    t2 = clock()
    chi, inv = ilsqr(local, valid, voxel_mm, b0_direction)
    t3 = clock()
    if not chi.isfinite().all() or not chi[valid].std() > 0:
        raise ValueError("Invalid QSM inversion")
    qc = dict(Units="ppb", reference="unreferenced", field=field, background=bg, inversion=inv,
              voxel_mm=voxel_mm, valid_voxels=int(valid.sum()), input_voxels=int(mask.sum()),
              seconds=dict(phase=t1-t0, vsharp=t2-t1, ilsqr=t3-t2, compute=t3-t0))
    return dict(QSM_recon=chi.masked_fill(~valid,0), QSM_input_mask=valid,
                total_field_ppb=total, local_field_ppb=local, phase_reliable_mask=reliable), qc


def check_echoes(mags, phases, ref):
    """Confirm one-to-one calibrated phase pairing from the decoded sidecars."""
    if len(mags) != len(phases) or len(mags)<2:
        raise ValueError("Paired GRE magnitude/phase echoes required")
    check_vendor([*mags, *phases])
    profiles = []
    for mag, phase in zip(mags,phases):
        if not np.isclose(float(mag["EchoTime"]), float(phase["EchoTime"]), atol=1e-7, rtol=1e-5):
            raise ValueError("Phase and magnitude echo times differ")
        for name in ("MagneticFieldStrength", "ImagingFrequency", "Manufacturer", "QSMPhaseSign",
                     "QSMReadout", "QSMB0Direction"):
            if name in mag and name in phase and mag[name] != phase[name]:
                raise ValueError("Conflicting echo metadata: "+name)
        profiles.append(acquisition({**mag, **phase, "Units":phase.get("Units")}, ref.affine))
    if any(p != profiles[0] for p in profiles):
        raise ValueError("Inconsistent GRE protocols or sign across echoes")
    return profiles[0]


def reconstruction_files():
    maps = ("QSM_recon", "QSM_input_mask", "total_field_ppb", "local_field_ppb", "phase_reliable_mask")
    return [key + ext for key in maps for ext in (".nii.gz", ".json")] + [
        "reconstruction.json", "reconstruction.png"]


def reconstruct_files(magnitudes, phases, brain_mask, output, *, device="cuda:0", config=None):
    """Explicit mask, matched echo lists or two 4D/5D images (with config)."""
    started = time.perf_counter()
    output = Path(output)
    if device != "cpu" and torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if (output/"QSM_vendor.nii.gz").exists():
        raise ValueError("Use a new output directory separate from scanner QSM")
    mags, phs = [list(map(Path,x)) for x in (magnitudes, phases)]
    if not mags or len(mags)!=len(phs):
        raise ValueError("Specify corresponding magnitude and phase files")
    ref = nb.load(mags[0])
    if len(ref.shape) not in (3,4,5) or (ref.ndim > 3 and len(mags) != 1):
        raise ValueError("Expected XYZ, XYZE or XYZEC")
    def load(p, shape):
        im = nb.load(p)
        if im.shape != shape or not np.allclose(im.affine,ref.affine,atol=.001,rtol=1e-5):
            raise ValueError("Mismatched QSM grids")
        return torch.as_tensor(np.asarray(im.dataobj,dtype=np.float32),device=device)
    def pack(paths):
        if len(paths)==1:
            return load(paths[0],ref.shape)
        return torch.stack([load(path,ref.shape) for path in paths],3)
    if config is not None and ref.ndim == 3:
        raise ValueError("Per-echo inputs require paired sidecars, not a stacked configuration")
    if config is None:
        if ref.ndim!=3:
            raise ValueError("Supply an acquisition JSON with TE list for stacked echoes")
        m, p = [[json.loads(sidecar(f).read_text(encoding="utf-8-sig")) for f in seq] for seq in (mags,phs)]
        params = check_echoes(m,p,ref)
        tes = [f["EchoTime"] for f in m]
        maker = m[0]["Manufacturer"]
        metadata = [sidecar(f) for f in mags+phs]
    else:
        cfg = json.loads(Path(config).read_text(encoding="utf-8-sig"))
        check_vendor([cfg])
        params = acquisition(cfg,ref.affine)
        tes = cfg["EchoTime"]
        maker = cfg["Manufacturer"]
        metadata = [Path(config)]
    aliases = {path.resolve() for path in [*mags, *phs, *metadata, Path(brain_mask)]}
    if any((output/name).resolve() in aliases for name in reconstruction_files()):
        raise ValueError("Separate reconstruction outputs from input files")
    mask = load(brain_mask,ref.shape[:3])
    if not ((mask==0)|(mask==1)).all():
        raise ValueError("Use a binary brain mask")
    params["ge_three_echo"] = (len(tes) == 3 and ref.ndim != 5 and
                               maker.strip().lower() in {"ge", "ge medical systems", "ge healthcare"})
    maps, info = reconstruct(pack(mags),pack(phs),mask.bool(),tes,**params)
    info.update(magnitude_sha256=list(map(digest,mags)),phase_sha256=list(map(digest,phs)),
                metadata_sha256=list(map(digest,metadata)),brain_mask_sha256=digest(brain_mask))
    output.mkdir(parents=True,exist_ok=True)
    for name, data in maps.items():
        path = output/(name+".nii.gz")
        arr = data.byte() if data.dtype==torch.bool else data.float()
        image = nb.Nifti1Image(arr.cpu().numpy(),ref.affine)
        image.header.set_xyzt_units("mm","sec")
        nb.save(image,path)
        row = dict(Units="binary" if name.endswith("mask") else "ppb",ImageSHA256=digest(path),
                   Source="FNIT",Details="reconstruction.json")
        sidecar(path).write_text(json.dumps(row,indent=2)+"\n")
    provenance = dict(Units="ppb",SourceUnits="rad",UnitSource="FNIT V-SHARP and iLSQR",
                      Reconstruction="FNIT",SignInverted=False,PhysicalPolarityConfirmed=False,
                      PhaseSign=params["phase_sign"],MaskSHA256=digest(output/"QSM_input_mask.nii.gz"),
                      PhaseSHA256=info["phase_sha256"],MagnitudeSHA256=info["magnitude_sha256"],
                      MetadataSHA256=info["metadata_sha256"],BrainMaskSHA256=info["brain_mask_sha256"])
    info["QSMProvenance"] = provenance
    row = dict(Units="ppb",units="ppb",UnitsConfirmed=True,PhysicalPolarityConfirmed=False,
               ImageSHA256=digest(output/"QSM_recon.nii.gz"),reference="unreferenced",
               SignInverted=False,QSMProvenance=provenance)
    (output/"QSM_recon.json").write_text(json.dumps(row,indent=2)+"\n")
    _qc(maps, output)
    info["seconds"]["with_io"] = time.perf_counter()-started
    (output/"reconstruction.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    return info


def _qc(maps, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    valid = maps["QSM_input_mask"].cpu().numpy()
    z = int(valid.sum((0, 1)).argmax())
    fig = Figure(figsize=(10, 3.4), constrained_layout=True)
    FigureCanvasAgg(fig)
    for ax, key, title in zip(fig.subplots(1, 3),
            ("total_field_ppb", "local_field_ppb", "QSM_recon"),
            ("Total field", "Local field", "Susceptibility")):
        plane = maps[key][:, :, z].cpu().numpy()
        slice_data = np.ma.masked_where(~valid[:, :, z], plane)
        limit = max(float(np.percentile(np.abs(slice_data.compressed()), 99)), 1.)
        art = ax.imshow(slice_data.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(art, ax=ax, fraction=.045)
    fig.suptitle(f"Native GRE    /    slice {z}    /    ppb, before CSF referencing")
    fig.savefig(output/"reconstruction.png", dpi=125)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("magnitude", "phase"):
        parser.add_argument("--"+name,nargs="+",type=Path,required=True)
    for name in ("mask", "output", "config"):
        parser.add_argument("--"+name,type=Path,required=name!="config")
    parser.add_argument("--device",default="cuda:0")
    a = parser.parse_args()
    info = reconstruct_files(a.magnitude,a.phase,a.mask,a.output,device=a.device,config=a.config)
    print(json.dumps(info["seconds"]))


if __name__ == "__main__":
    main()
