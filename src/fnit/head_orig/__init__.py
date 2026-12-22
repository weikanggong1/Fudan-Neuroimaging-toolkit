"""FNIT outputs for independent HEAD reference runs."""


def FNIT_Head_orig(source, destination=None, *, mra=None, peer=None, qc=None, supplement=None,
                   compact=False):
    """Export a finalized reference visit and return its verified counts.

    source and destination are visit directories. Optional mra and supplement
    directories contain completed results from that same reference visit.
    qc points to hash-bound figures. peer is used for comparison only.
    compact uses sub-<label>/ses-<visit> and retains verified fsLR time series.
    """
    from ._layout import convert
    return convert(source, destination, mra=mra, peer=peer, qc=qc, supplement=supplement,
                   compact=compact)


__all__ = ("FNIT_Head_orig",)
