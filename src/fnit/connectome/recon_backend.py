"""Explicit, content-addressed anatomy sources for the connectome pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import re
from typing import Mapping

import nibabel as nib
import numpy as np


CORE_FILES = (
    "mri/brain.mgz", "mri/aparc+aseg.mgz", "mri/ribbon.mgz",
    "surf/lh.white", "surf/rh.white", "surf/lh.pial", "surf/rh.pial",
)
FNIT_OPTIONS = {"weights_dir", "assets_dir", "threads", "profile_stages", "cuda_allocator_cache"}
MESH_PROFILE = "single-t1-mesh-261"


@dataclass(frozen=True)
class ReconSubjectResult:
    """Completed subject, stage decision, and serialisable source provenance."""

    subject_dir: Path
    stage: str
    metadata: dict


def file_fingerprint(path: str | Path) -> dict:
    """Hash file contents in bounded buffers; modification time is not identity."""
    file = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(file), "size": file.stat().st_size, "sha256": digest.hexdigest()}


def _tree_fingerprint(directory: Path, *, source: bool = False) -> dict:
    records = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or "license" in path.name.lower():
            continue
        if source and path.suffix not in {".py", ".hpp", ".cpp", ".cu", ".cuh"}:
            continue
        records[str(path.relative_to(directory))] = file_fingerprint(path)
    return records


def _digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _atomic_record(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def resolve_recon_backend(recon_backend: str, provided: str | Path | None) -> str:
    """Resolve auto without falling back from FNIT to official FreeSurfer."""
    if recon_backend not in {"auto", "provided", "fnit"}:
        raise ValueError("recon_backend must be auto, provided or fnit")
    backend = ("provided" if provided is not None else "fnit") if recon_backend == "auto" else recon_backend
    if backend == "provided" and provided is None:
        raise ValueError("recon_backend='provided' requires freesurfer_subject_dir")
    if backend != "provided" and provided is not None:
        raise ValueError("freesurfer_subject_dir requires recon_backend='auto' or 'provided'")
    return backend


def _options(backend: str, options: Mapping | None) -> dict:
    if options is not None and not isinstance(options, Mapping):
        raise ValueError("recon_options must be a mapping")
    values = dict(options or {})
    allowed = FNIT_OPTIONS if backend == "fnit" else set()
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unsupported {backend} recon_options: {sorted(unknown)}")
    if backend == "provided":
        return values
    threads = values.setdefault("threads", 4)
    if isinstance(threads, bool) or not isinstance(threads, Integral) or threads < 1:
        raise ValueError("recon_options['threads'] must be a positive integer")
    values["threads"] = int(threads)
    for name in ("weights_dir", "assets_dir"):
        if values.get(name) is None:
            raise ValueError(f"FNIT recon-all requires recon_options['{name}']; use the FNIT asset installers")
        directory = Path(values[name]).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        values[name] = str(directory)
    if "profile_stages" in values and not isinstance(values["profile_stages"], bool):
        raise ValueError("recon_options['profile_stages'] must be bool")
    if values.get("cuda_allocator_cache", "auto") not in ("auto", "enabled", "disabled"):
        raise ValueError("invalid recon_options['cuda_allocator_cache']")
    return values


def validate_recon_configuration(
    recon_backend: str = "auto", *, freesurfer_subject_dir: str | Path | None = None,
    recon_options: Mapping | None = None,
) -> tuple[str, dict]:
    """Validate source selection and options before starting expensive DWI steps."""
    backend = resolve_recon_backend(recon_backend, freesurfer_subject_dir)
    return backend, _options(backend, recon_options)


def _outputs_passed(validation: object, count: int) -> bool:
    return (isinstance(validation, dict) and validation.get("status") == "passed"
            and validation.get("expected") == count and validation.get("present") == count
            and validation.get("missing") == [])


def _mesh_receipt(path: Path, required: tuple[str, ...], input_sha256: str | None) -> dict:
    from ..recon_all.expected_outputs import paths

    if not path.is_file():
        raise ValueError("FNIT recon-all is missing its completion report")
    report = json.loads(path.read_text())
    if not isinstance(report, dict):
        raise ValueError("Invalid FNIT recon-all report")
    stages = report.get("stages")
    guard = report.get("stage_program_boundary", {})
    if (report.get("status") != "complete"
            or report.get("backend") != "mesh" or report.get("profile") != MESH_PROFILE
            or report.get("native_programs_used") is not False
            or not isinstance(guard, dict) or guard.get("enabled") is not True
            or guard.get("attempted_forbidden") != []
            or not _outputs_passed(report.get("output_validation"), len(paths()))
            or not _outputs_passed(report.get("extended_output_validation"), len(required))
            or not isinstance(report.get("mesh_validation"), dict)
            or report["mesh_validation"].get("status") != "passed"
            or not isinstance(stages, list) or not stages
            or any(not isinstance(stage, dict) or stage.get("error")
                   or stage.get("status", "complete") in {"failed", "incomplete", "running"}
                   for stage in stages)):
        raise ValueError("FNIT mesh report is not complete with all stages, outputs and meshes passed")
    mesh_path = path.with_name("mesh_report.json")
    if not mesh_path.is_file():
        raise ValueError("FNIT reconstruction is missing its mesh report")
    mesh = json.loads(mesh_path.read_text())
    if (not isinstance(mesh, dict) or mesh.get("all_paths_present") is not True
            or mesh.get("missing") != [] or not isinstance(mesh.get("generated"), list)
            or sorted(mesh["generated"]) != sorted(required)):
        raise ValueError("FNIT mesh report has an incomplete output catalogue")
    digest = report.get("input_sha256")
    if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or digest != mesh.get("input_sha256") or (input_sha256 is not None and digest != input_sha256)):
        raise ValueError("FNIT mesh report does not match the input T1 SHA-256")
    return report


def inspect_recon_subject(
    subject_dir: str | Path, *, full_fnit: bool = False, expected_input_sha256: str | None = None,
) -> dict:
    """Read-only format/geometry checks and hashes of anatomy files actually present.

    Provided subjects need the seven core files. Surface templates additionally
    require matching annotation/sphere files, checked by their atlas builder.
    FNIT-generated subjects require all 261 outputs and the complete public report.
    This checks usable data and completion, rather than official numeric equality.
    """
    subject = Path(subject_dir).expanduser().resolve()
    if not subject.is_dir():
        raise FileNotFoundError(subject)
    required = CORE_FILES
    if full_fnit:
        from ..recon_all.mesh_outputs import extended_paths
        required = extended_paths()
    missing = [name for name in required if not (subject / name).is_file() or not (subject / name).stat().st_size]
    if missing:
        raise ValueError(f"incomplete recon-all subject directory {subject}: {missing}")
    images = {name: nib.load(subject / name) for name in CORE_FILES[:3]}
    brain = images[CORE_FILES[0]]
    if len(brain.shape) != 3 or not np.isfinite(brain.affine).all() or abs(np.linalg.det(brain.affine[:3, :3])) < 1e-10:
        raise ValueError("recon-all brain must be a 3D image with a finite invertible affine")
    for name, image in images.items():
        if image.shape != brain.shape or not np.allclose(image.affine, brain.affine, rtol=0, atol=1e-5):
            raise ValueError(f"recon-all volume geometry mismatch: {name}")
        values = np.asarray(image.dataobj)
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite recon-all volume: {name}")
        if name != "mri/brain.mgz" and ((values < 0).any() or not np.equal(values, np.round(values)).all()):
            raise ValueError(f"recon-all segmentation must contain nonnegative integer labels: {name}")
    hemispheres = {}
    for hemi in ("lh", "rh"):
        reference_faces = reference_vertices = None
        hemispheres[hemi] = {}
        for surface in ("white", "pial"):
            vertices, faces = nib.freesurfer.read_geometry(str(subject / f"surf/{hemi}.{surface}"))
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
                    or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
                    or not len(faces) or (faces < 0).any() or (faces >= len(vertices)).any()):
                raise ValueError(f"invalid recon-all surface: {hemi}.{surface}")
            if reference_faces is not None and (vertices.shape != reference_vertices or not np.array_equal(faces, reference_faces)):
                raise ValueError(f"recon-all white/pial vertex or face correspondence mismatch: {hemi}")
            reference_faces, reference_vertices = faces, vertices.shape
            hemispheres[hemi][surface] = {"vertices": len(vertices), "faces": len(faces)}
    report = None
    report_path = subject / "fnit-native-free-run.json"
    if full_fnit:
        report = _mesh_receipt(report_path, required, expected_input_sha256)
    # Include annotations, surfaces and volumes so an edited supplied atlas or
    # structure invalidates downstream anatomy even when size/mtime is unchanged.
    records = {}
    for directory_name in ("mri", "surf", "label"):
        directory = subject / directory_name
        if directory.exists():
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    records[str(path.relative_to(subject))] = file_fingerprint(path)
    for name in required:
        if name not in records:
            records[name] = file_fingerprint(subject / name)
    if full_fnit:
        records["mesh_report.json"] = file_fingerprint(subject / "mesh_report.json")
    if report_path.is_file():
        records[report_path.name] = file_fingerprint(report_path)
    return {"subject_dir": str(subject), "shape": [int(value) for value in brain.shape],
            "affine": brain.affine.tolist(), "surface_geometry": hemispheres,
            "files": records, "content_sha256": _digest(records),
            "completion_scope": "FNIT mesh 261 outputs and completion reports" if full_fnit else "readable core anatomy and compatible geometry",
            "numeric_equivalence": "not_assessed",
            "reconstruction_report": {name: report.get(name) for name in ("backend", "profile", "status", "total_seconds", "numeric_validation")} if report else None}


def _execution_identity(t1: Path, options: dict, device: str) -> dict:
    identity = {"schema_version": 2, "backend": "fnit", "profile": MESH_PROFILE,
                "input": file_fingerprint(t1), "options": options}
    identity["device"] = device
    identity["source"] = _tree_fingerprint(Path(__file__).resolve().parents[1], source=True)
    identity["resources"] = {name: _tree_fingerprint(Path(options[name])) for name in ("weights_dir", "assets_dir")}
    return identity


def prepare_recon_subject(
    t1: str | Path | None, output_dir: str | Path, *, subject_name: str,
    freesurfer_subject_dir: str | Path | None = None, recon_backend: str = "auto",
    recon_options: Mapping | None = None, device: str = "cuda:0", overwrite: bool = False,
) -> ReconSubjectResult:
    """Produce/read a complete subject and reuse only unchanged successful results.

    auto uses the supplied subject, otherwise FNIT. Failed/changed results are retained;
    a new attempt uses a fresh subject directory. Source subjects are never edited.
    Raw T1 uses the public single-subject mesh API on one explicit CUDA device.
    """
    backend, options = validate_recon_configuration(recon_backend, freesurfer_subject_dir=freesurfer_subject_dir, recon_options=recon_options)
    if backend == "provided":
        anatomy = inspect_recon_subject(freesurfer_subject_dir)
        return ReconSubjectResult(Path(anatomy["subject_dir"]), "supplied", {"resolved_backend": backend, "anatomy": anatomy})
    if not isinstance(subject_name, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", subject_name) is None:
        raise ValueError("subject_name must contain only letters, digits, _, ., -")
    if t1 is None:
        raise FileNotFoundError("T1w missing; supply t1 or a completed recon-all subject directory")
    image = Path(t1).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    device = str(device)
    if not re.fullmatch(r"cuda:[0-9]+", device):
        raise ValueError("FNIT mesh reconstruction requires an explicit CUDA device such as cuda:0")
    identity = _execution_identity(image, options, device)
    input_sha256 = identity["input"]["sha256"]
    fingerprint = _digest(identity)
    root = Path(output_dir).expanduser().resolve()
    state_path = root / "anatomy" / "state" / f"{backend}-{subject_name}-{fingerprint}.json"
    if not overwrite and state_path.is_file():
        try:
            state = json.loads(state_path.read_text())
            if (state.get("status") == "complete" and state.get("identity") == identity
                    and state.get("execution_sha256") == fingerprint
                    and state.get("input_sha256") == input_sha256):
                anatomy = inspect_recon_subject(state["subject_dir"], full_fnit=True,
                                                expected_input_sha256=input_sha256)
                if anatomy["content_sha256"] == state.get("anatomy", {}).get("content_sha256"):
                    return ReconSubjectResult(Path(state["subject_dir"]), "skipped", dict(state, resolved_backend=backend))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            # An unreadable/tampered result never passes as a completed cache.
            pass
    subjects_dir = root / "anatomy" / backend
    base = f"{subject_name}-{fingerprint[:12]}"
    subject = subjects_dir / base
    attempt = 1
    while subject.exists():
        attempt += 1
        subject = subjects_dir / f"{base}-attempt-{attempt}"
    subjects_dir.mkdir(parents=True, exist_ok=True)
    from ..recon_all import FNIT_recon_all
    FNIT_recon_all(t1=image, subject_dir=subject, backend="mesh", device=device, **options)
    if _execution_identity(image, options, device) != identity:
        raise RuntimeError("recon-all source, input or resource contents changed during execution; completion cache not published")
    anatomy = inspect_recon_subject(subject, full_fnit=True, expected_input_sha256=input_sha256)
    state = {"status": "complete", "resolved_backend": backend, "identity": identity,
             "input_sha256": input_sha256, "execution_sha256": fingerprint,
             "subject_dir": str(subject), "anatomy": anatomy, "command": None}
    # Completion is published only after the public API and output checks succeed.
    _atomic_record(state_path, state)
    return ReconSubjectResult(subject, "completed", state)
