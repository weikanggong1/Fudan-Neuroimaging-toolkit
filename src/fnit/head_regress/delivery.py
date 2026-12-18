"""Check provenance across the public native, MNI and fsLR products."""
from pathlib import Path
import hashlib
import json
import numpy as np
import nibabel as nb

from . import COLUMNS, MODEL


def _read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def _sha(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_delivery(session):
    """Fail on unregressed, mixed or stale BOLD, allowing missing fMRI."""
    session = Path(session)
    native = session / "func"
    mni = session / "mni/func"
    series = list(mni.glob("*_bold.nii.gz"))
    ciftis = list(mni.rglob("*.dtseries.nii"))
    image = native / "clean_native.nii.gz"
    signals = native / "surface/fsLR32k"
    design = native / "nuisance.tsv"
    if any(mni.rglob("*preAROMA*")):
        raise ValueError("Unregressed pre-AROMA series in the standard-space output")
    if not series and not ciftis and not image.exists() and not any(signals.glob("*.func.gii")):
        if design.exists() or (native / "nuisance.json").exists():
            raise ValueError("Missing regressed BOLD output")
        return None
    if len(series) != 1 or not series[0].name.endswith("_desc-AROMA_bold.nii.gz"):
        raise ValueError("Expected a single regressed MNI BOLD time series")
    report = native / "nuisance.json"
    if not design.is_file() or not report.is_file():
        raise ValueError("This visit lacks the HEAD nuisance fit. Recompute fMRI before packaging.")
    fit = _read(report)
    evidence = _read(native / "volume_qc.json").get("nuisance") or {}
    native_shape = nb.load(image).shape
    mapped = nb.load(series[0])
    if (len(native_shape) != 4 or mapped.shape != (91, 109, 91, native_shape[3])
            or not np.allclose(mapped.header.get_zooms()[:3], 2)):
        raise ValueError("Inconsistent native and MNI BOLD series")
    nt = native_shape[3]
    names = design.read_text(encoding="ascii").splitlines()[0].split("\t")
    d = np.loadtxt(design, delimiter="\t", skiprows=1, ndmin=2)
    motion = np.loadtxt(native / "motion.par", ndmin=2)
    if (fit.get("model") != MODEL or evidence.get("model") != MODEL
            or names != list(COLUMNS) or fit.get("columns") != names or d.shape != (nt, 14)
            or not np.isfinite(d).all() or motion.shape != (nt, 6)
            or not np.allclose(d[:, 2:8], motion, rtol=1e-6, atol=1e-8)
            or not np.allclose(d[:, 8:], np.diff(d[:, 2:8], axis=0, prepend=d[:1, 2:8]),
                               rtol=1e-6, atol=1e-8)
            or fit.get("n_volumes") != nt or fit.get("design_sha256") != _sha(design)):
        raise ValueError("Invalid 14-column regression design")
    for key, path in (("report", report), ("design", design), ("native", image)):
        if evidence.get(key + "_sha256") != _sha(path):
            raise ValueError("Regression provenance mismatch: " + key)
    meta = _read(series[0].with_name(series[0].name[:-7] + ".json"))
    if meta.get("nuisance") != evidence or meta.get("sha256") != _sha(series[0]):
        raise ValueError("Regressed MNI BOLD binding mismatch")
    if not ciftis and not any(signals.glob("*.func.gii")) and not (native / "surface_qc.json").exists():
        return evidence
    cifti = mni / "surface/rest.91k.dtseries.nii"
    if ciftis != [cifti] or nb.load(cifti).shape != (nt, 91282):
        raise ValueError("Missing or mismatched fsLR CIFTI")
    record = _read(native / "surface_qc.json")
    hashes = record.get("signal_sha256", {})
    expected = hashes.get(cifti.name, record.get("cifti_sha256"))
    if record.get("nuisance") != evidence or expected != _sha(cifti):
        raise ValueError("CIFTI does not match this BOLD regression")
    selected = {side + ".rest" + smooth + ".func.gii" for side in "LR" for smooth in ("", ".sm2")}
    if {f.name for f in signals.glob("*.func.gii")} != selected:
        raise ValueError("Unexpected set of fsLR time series")
    for name in selected:
        expected = hashes.get("fsLR32k/" + name, record.get("fsLR_sha256", {}).get(name))
        if expected != _sha(signals / name):
            raise ValueError("Unverified fsLR time series: " + name)
    return evidence


def network_manifest(session):
    """Record the CSV files in the delivery and preserve source TSV provenance."""
    directory = Path(session) / "func/networks"
    for path in sorted(directory.glob("*_metadata.json")):
        record = _read(path)
        if not record.get("files"):
            continue
        had_sources = "source_files" in record
        raw = record.setdefault("source_files", record["files"])
        if not had_sources and "files_sha256" in record:
            record["source_files_sha256"] = record["files_sha256"]
        names = []
        for f in raw:
            if Path(f).name != f or not f.endswith(".tsv"):
                raise ValueError("Unexpected network source filename")
            names.append(str(Path(f).with_suffix(".csv")) if f.split("_")[0].isdigit() else f)
        record["files"] = names
        record["files_sha256"] = {name: _sha(directory / name) for name in names}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
