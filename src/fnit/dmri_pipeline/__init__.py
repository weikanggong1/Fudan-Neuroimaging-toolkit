"""Single-subject diffusion preprocessing and standard-space pipelines."""

from importlib import import_module

__all__ = [
    "DMRIPipeline",
    "DMRIPipelineResult",
    "STANDARD_MAP_NAMES",
    "FNIT_dMRIPipeline",
    "FNIT_tbss_dti",
]


def __getattr__(name):
    # Standalone TBSS needs neither raw DWI correction nor model fitting.
    if name not in __all__:
        raise AttributeError(name)
    module = ".tbss_dti" if name == "FNIT_tbss_dti" else ".pipeline"
    target = "DMRIPipeline" if name == "FNIT_dMRIPipeline" else name
    value = getattr(import_module(module, __name__), target)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
