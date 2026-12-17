"""FEAT-compatible temporal preprocessing subfunctions."""

from .temporal import (
    gaussian_highpass,
    gaussian_highpass_matrix,
    grand_mean_scale,
    highpass_nifti,
    scale_nifti,
)

from .motion_reference import motion_reference
from .feat_scaling import feat_scaling

__all__ = [
    "motion_reference",
    "feat_scaling",
    "gaussian_highpass",
    "gaussian_highpass_matrix",
    "grand_mean_scale",
    "highpass_nifti",
    "scale_nifti",
]

FNIT_bold_reference = motion_reference
FNIT_feat_scaling = feat_scaling
__all__.extend(["FNIT_bold_reference", "FNIT_feat_scaling"])
