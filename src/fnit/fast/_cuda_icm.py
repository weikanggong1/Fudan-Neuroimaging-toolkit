"""One ordered FAST mixel ICM pass on CUDA, relaxed in parallel to a fixed point.

The z/y/x scan uses the new label of each predecessor and the *initial*
label of each successor. A synchronous sweep with the successors frozen
therefore solves a triangular recurrence. Dependencies strictly decrease
x + 2*y + 3*z, so after max(level)+1 sweeps every label is final. An
unchanged sweep is an exact early exit, with no tolerance or iteration cap.
"""

import torch

from ._fsl_scan import libdevice, tl, triton

if triton is not None:
    from ._fsl_scan import _compatibility

    @triton.jit
    def _icm_step(
        P, Frozen, Previous, Next, Neighbours, Weights, Changed, N, BETA, BLOCK: tl.constexpr
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = i < N
        old = tl.load(Previous + i, active, 6)
        c0 = tl.full((BLOCK,), 0.0, tl.float32)
        c1 = tl.full((BLOCK,), 0.0, tl.float32)
        c2 = tl.full((BLOCK,), 0.0, tl.float32)
        c3 = tl.full((BLOCK,), 0.0, tl.float32)
        c4 = tl.full((BLOCK,), 0.0, tl.float32)
        c5 = tl.full((BLOCK,), 0.0, tl.float32)
        for k in tl.static_range(18):
            j = tl.load(Neighbours + k * N + i, active, N)
            if k < 9:
                label = tl.load(Previous + j)
            else:
                label = tl.load(Frozen + j)
            w = tl.where(j != N, tl.load(Weights + k), 0.0)
            c0 += w * _compatibility(label, 0)
            c1 += w * _compatibility(label, 1)
            c2 += w * _compatibility(label, 2)
            c3 += w * _compatibility(label, 3)
            c4 += w * _compatibility(label, 4)
            c5 += w * _compatibility(label, 5)
        best = tl.full((BLOCK,), -1.0, tl.float32)
        new = tl.full((BLOCK,), 0, tl.int32)
        for candidate in tl.static_range(6):
            if candidate == 0:
                clique = c0
            elif candidate == 1:
                clique = c1
            elif candidate == 2:
                clique = c2
            elif candidate == 3:
                clique = c3
            elif candidate == 4:
                clique = c4
            else:
                clique = c5
            score = tl.load(P + candidate * N + i, active, 0.0) * libdevice.exp(
                (BETA * clique).to(tl.float32)
            )
            improve = score > best
            new = tl.where(improve, candidate, new)
            best = tl.where(improve, score, best)
        tl.store(Next + i, new, active)
        tl.store(Changed + tl.program_id(0), tl.max((active & (new != old)).to(tl.int32), 0))


def ordered_icm(probabilities, edges, beta, limit):
    """One original-order pass over the compact brain graph."""
    n = probabilities.shape[1]
    grid = (triton.cdiv(n, 128),)
    changed = torch.empty(grid, device=probabilities.device, dtype=torch.int32)
    # Code 0 represents pure CSF inside the brain. Sentinel N has no weight.
    frozen = torch.nn.functional.pad(probabilities.argmax(0).int(), (0, 1), value=6)
    current = frozen
    buffers = (frozen.clone(), frozen.clone())
    weights = edges[1].float()
    for step in range(limit):
        target = buffers[step % 2]
        _icm_step[grid](
            probabilities,
            frozen,
            current,
            target,
            edges[0],
            weights,
            changed,
            n,
            float(beta),
            128,
            enable_fp_fusion=False,
        )
        current = target
        if step % 4 == 3 and not bool(changed.any()):
            break
    return current[:-1]
