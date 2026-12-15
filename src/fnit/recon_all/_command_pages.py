"""Limit Linux large-page compaction during a single reconstruction and restore on exit."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys

_PR_SET_THP_DISABLE = 41
_PR_GET_THP_DISABLE = 42


def _page_control():
    if sys.platform != "linux":
        return None
    try:
        # Only change the policy on hosts that request THP for all allocations.
        policy = Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text()
        if "[always]" not in policy:
            return None
        from ctypes import CDLL
        return CDLL(None).prctl
    except (AttributeError, OSError):
        return None


@contextmanager
def reconstruction_command_pages():
    """Keep existing opt-outs, avoid system writes and restore the invoking process."""
    control = _page_control()
    changed = (control is not None
               and control(_PR_GET_THP_DISABLE, 0, 0, 0, 0) == 0
               and control(_PR_SET_THP_DISABLE, 1, 0, 0, 0) == 0)
    try:
        yield "disabled_for_command" if changed else "inherited"
    finally:
        if changed and control(_PR_SET_THP_DISABLE, 0, 0, 0, 0) != 0:
            raise OSError("Failed to restore the original process huge-page setting")
