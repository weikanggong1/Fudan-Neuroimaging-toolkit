"""Reduce staged HEAD outputs only after checking the retained time series."""
from pathlib import Path

from .delivery import verify_delivery


def compact_surface(root: Path) -> list[str]:
    """Drop redundant time series in an unpublished visit, never surface geometry."""
    root = Path(root).resolve(strict=True)
    if (root / "validation/files.sha256").exists():
        raise ValueError("Refusing to edit a sealed delivery")
    cifti = root / "mni/func/surface/rest.91k.dtseries.nii"
    if not cifti.is_file():
        return []
    surface = root / "func/surface"
    candidates = [surface / space / (side + ".rest.func.gii")
                  for space in ("native", "fsaverage") for side in "LR"]
    targets = [p for p in candidates if p.exists() or p.is_symlink()]
    if not targets:
        return []
    if any(p.resolve() != p or not p.is_file() for p in [*targets, cifti]):
        raise ValueError("Unexpected link or non-file in staged surface data")
    # Includes the regression design, CIFTI shape, both fsLR hemispheres,
    # smoothed signals, and the hashes in the volume and surface QC records.
    if not verify_delivery(root):
        raise ValueError("Missing BOLD regression evidence")
    for path in targets:
        path.unlink()
    return [p.relative_to(root).as_posix() for p in targets]
