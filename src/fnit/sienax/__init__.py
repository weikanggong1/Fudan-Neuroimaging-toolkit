"""Estimate native and head-size normalised tissue volumes on CUDA."""
from pathlib import Path
import time

from ._skull import run_skull, save
from ._tissue import run_tissue

__all__ = ["FNIT_sienax", "run", "run_tissue", "run_skull"]


def run(anat, assets, out):
    """Use aligned T1 and FAST derivatives to estimate volumes and a skull scale.

    All parameters are directories. See README.md for file names and geometry.
    Missing regional masks suppress only the affected tissue volumes.
    """
    anat, assets, out = map(Path, (anat, assets, out))
    if out.resolve() in (anat.resolve(), assets.resolve()):
        raise ValueError("Use a separate output directory")
    started = time.monotonic()
    native = run_tissue(anat, assets, out)
    scaled = run_skull(anat, assets, out, tissue=out / "tissue.json")
    report = dict(native_mm3=native, **scaled, seconds=time.monotonic() - started)
    save(out / "report.json", report)
    return report


FNIT_sienax = run
