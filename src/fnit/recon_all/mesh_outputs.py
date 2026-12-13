"""Single-T1 CUDA research deliverables, separate from native run bookkeeping."""
import json
from pathlib import Path

from .expected_outputs import paths


def extended_paths():
    """The 261 scientific files from a single-T1 v8.2 run (no script or log files)."""
    from .assets import ASSET_FILES
    mni = "mri/transforms/synthmorph.1.0mm.1.0mm/"
    m305 = "mri/transforms/synthmorph.mni305/"
    volumes = (
        "mri/aseg.auto_noCCseg.mgz", "mri/rawavg2orig.lta", "mri/segment.dat",
        "mri/transforms/cc_up.lta", "mri/transforms/talairach.lta",
        "mri/transforms/talairach.xfm.lta", "mri/transforms/talairach.xfm",
        mni+"aff.lta", mni+"reg.invol_to_targ.lta", mni+"reg.invol_to_targ.xfm",
        mni+"reg.targ_to_invol.lta", m305+"aff.lta", m305+"reg.invol_to_targ.lta",
        m305+"reg.targ_to_invol.lta",
    )
    surfaces = ("orig.nofix", "smoothwm.nofix", "inflated.nofix", "qsphere.nofix",
                "orig.premesh", "defect_labels", "defect_borders", "defect_chull",
                "defects.pointset", "white.H", "white.K", "fsaverage.sphere.reg")
    labels = tuple(sorted("label/"+Path(k).name for k in ASSET_FILES
                          if k.startswith("subjects/fsaverage/label/") and k.endswith(".label")))
    tables = ("aparc.annot", "aparc.annot.DKTatlas", "aparc.annot.a2009s",
              "BA_exvivo", "BA_exvivo.thresh")
    hemis = ("lh", "rh")
    result = (
        *paths(), *volumes, *labels,
        *(f"surf/{h}.{key}" for h in hemis for key in surfaces),
        *(f"surf/autodet.gw.stats.{h}.dat" for h in hemis),
        *(f"label/{h}.{key}.label" for h in hemis
          for key in ("cortex", "cortex+hipamyg", "nofix.cortex")),
        *(f"label/{key}.ctab" for key in tables),
    )
    if len(result) != 261 or len(set(result)) != 261:
        raise RuntimeError("The fixed T1 catalogue or fsaverage asset set has changed")
    return result


def validate_outputs(root, report):
    """Reject incomplete meshes and missing hole measurements before publishing a report."""
    required = {"lhSurfaceHoles", "rhSurfaceHoles", "SurfaceHoles"}
    counts = {}
    for line in (Path(root)/"stats/aseg.stats").read_text().splitlines():
        if line.startswith("# Measure "):
            key = line.split(",")[0].split()[-1]
            if key in required:
                counts[key] = float(line.split(",")[-2])
    if (set(counts) != required or any(not x.is_integer() or x < 0 for x in counts.values())
            or counts["SurfaceHoles"] != counts["lhSurfaceHoles"] + counts["rhSurfaceHoles"]):
        raise RuntimeError("Missing or inconsistent raw-surface Euler measurements")
    for h in ("lh", "rh"):
        if any(report["registration"][h][k]["flips"] for k in ("native", "registered")):
            raise RuntimeError(f"Invalid spherical orientation for {h}")
    report["surface_holes"] = counts
    report["expected_count"] = len(extended_paths())
    report["standard_count"] = len(paths())
    report["scope"] = "scientific outputs, excludes native logs, scripts and touch markers"


def write_run_log(root, report):
    """Record only FNIT operations and observed results, without native completion markers."""
    folder = Path(root) / "scripts"
    folder.mkdir(exist_ok=True)
    trace = {k: report[k] for k in ("profile", "input_sha256", "torch", "gpu", "precision",
                                    "expected_count", "screen_pass", "surface_holes", "seconds")}
    trace["engine"] = "FNIT"
    with (folder/"recon-all.log").open("x", encoding="utf-8") as stream:
        json.dump(trace, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with (folder/"recon-all-status.log").open("x", encoding="utf-8") as stream:
        for stage, seconds in trace["seconds"].items():
            stream.write(f"FNIT\t{stage}\t{seconds:.6f} s\n")
