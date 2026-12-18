"""Require a single post-ICA nuisance fit for native, standard and surface BOLD."""
import hashlib
import json


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def volume_binding(folder):
    report = read(folder / "nuisance.json")
    if report.get("model") != "WM_CSF_12motion":
        raise ValueError("Missing WM, CSF and 12-motion regression. Recompute fMRI in a fresh batch.")
    if report.get("design_sha256") != digest(folder / "nuisance.tsv"):
        raise ValueError("Changed nuisance design")
    for name in ("motion.par", "func2t1_world.mat", "func_mask.nii.gz"):
        if digest(folder / name) != report["sources"][name]:
            raise ValueError("Regression input changed: " + name)
    return dict(model=report["model"], design_sha256=report["design_sha256"],
                report_sha256=digest(folder / "nuisance.json"),
                native_sha256=digest(folder / "clean_native.nii.gz"),
                mni_sha256=digest(folder / "clean_mni.nii.gz"))


def verify_volume(folder):
    binding = volume_binding(folder)
    if read(folder / "volume_qc.json").get("nuisance") != binding:
        raise ValueError("BOLD volumes do not match their regression record. Select a fresh batch.")
    return binding


def surface_binding(folder, *, native=False):
    surface = folder / "surface"
    files = [f"fsLR32k/{side}.rest{suffix}.func.gii" for side in "LR" for suffix in ("", ".sm2")]
    files.append("rest.91k.dtseries.nii")
    if native:
        files.extend(f"native/{side}.rest.func.gii" for side in "LR")
    return {name: digest(surface / name) for name in files}


def verify_surface(folder, binding):
    record = read(folder / "surface_qc.json")
    if (record.get("nuisance") != binding
            or record.get("signal_sha256") != surface_binding(folder, native=not record.get("MSMAll"))):
        raise ValueError("Surface series do not match the volume nuisance fit. Select a fresh batch.")


def verify_registered(func, msm):
    binding = verify_volume(func)
    verify_surface(func, binding)
    verify_surface(msm, binding)
    if read(msm / "surface_qc.json").get("input_sha256") != digest(func / "surface/rest.91k.dtseries.nii"):
        raise ValueError("Registration was fit to a different BOLD series. Select a fresh batch.")
    return binding


def verify_network(folder, prefix, image_sha256):
    """Reject a stale or partially replaced network before exporting FC or amplitude."""
    path = folder / (prefix + "_metadata.json")
    if not path.is_file():
        if any(folder.glob("*_" + prefix + ".tsv")) or any(folder.glob("*_" + prefix + ".csv")):
            raise ValueError("Orphaned fMRI network outputs for " + prefix)
        return
    record = read(path)
    if record.get("input_sha256") != image_sha256:
        raise ValueError("Network source no longer matches " + prefix)
    files = {str(i) + "_" + prefix + ".tsv" for i in record["network_ids"]}
    files.add(prefix + "_timeseries.tsv")
    if set(record.get("files_sha256", {})) != files or len(files) != 4:
        raise ValueError("Incomplete fMRI network record for " + prefix)
    for filename in files:
        path = folder / filename
        if path.with_suffix(".csv").exists() or digest(path) != record["files_sha256"][filename]:
            raise ValueError("Changed fMRI network output " + filename)


def verify_export(work):
    """Return the audited model for IDP export. Motion-only sessions need no fit."""
    func = work / "func"
    msm = work / "msmall-v11"
    if not (func / "volume_qc.json").is_file():
        if any((func / f).exists() for f in ("networks", "surface_qc.json", "clean_native.nii.gz",
                                               "clean_mni.nii.gz")) or (msm / "surface_qc.json").exists():
            raise ValueError("Missing fMRI volume regression record")
        return None
    if (msm / "surface_qc.json").is_file():
        binding = verify_registered(func, msm)
        surface = msm
    else:
        binding = verify_volume(func)
        surface = func
        if (surface / "surface_qc.json").is_file():
            verify_surface(surface, binding)
    for dim in (25, 100):
        verify_network(func / "networks", f"volume_d{dim}", binding["mni_sha256"])
    if (surface / "surface_qc.json").is_file():
        signal = read(surface / "surface_qc.json")["signal_sha256"]["rest.91k.dtseries.nii"]
        for dim in (25, 50):
            verify_network(surface / "networks", f"surface_d{dim}", signal)
    elif any((func / "networks").glob("*_surface_d*")):
        raise ValueError("Unverified fMRI surface networks")
    return binding
