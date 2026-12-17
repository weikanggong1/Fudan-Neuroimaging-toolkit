"""Single-subject diffusion preprocessing and standard-space pipelines."""

from .pipeline import DMRIPipeline, DMRIPipelineResult, STANDARD_MAP_NAMES

__all__ = [
    "DMRIPipeline",
    "DMRIPipelineResult",
    "STANDARD_MAP_NAMES",
]

# 统一公开名称；保留成熟实现对象及其构造、调用和运行方法。
FNIT_dMRIPipeline = DMRIPipeline
__all__.append("FNIT_dMRIPipeline")

__all__.append("FNIT_tbss_dti")


def __getattr__(name):
    if name == "FNIT_tbss_dti":
        from .tbss_dti import FNIT_tbss_dti
        return FNIT_tbss_dti
    raise AttributeError(name)
