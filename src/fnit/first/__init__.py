"""CUDA fitting of Oxford FIRST shape and appearance models."""

from .pipeline import run_first

FNIT_first = run_first
__all__ = ["FNIT_first", "run_first"]
