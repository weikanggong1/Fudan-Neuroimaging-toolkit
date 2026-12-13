"""Deterministic FAST glibc stream on CUDA via modular jump-ahead."""

from functools import lru_cache

import numpy as np
import torch

from ._fsl_scan import GlibcRandom, tl, triton

_CHUNK = 4096


@lru_cache(maxsize=1)
def _transitions():
    # Row i encodes a linear combination of the previous 31 uint32 words.
    # Addition and multiplication are in the ring of integers modulo 2**32.
    rows = np.empty((_CHUNK + 31, 31), dtype=np.uint32)
    rows[:31] = np.eye(31, dtype=np.uint32)
    for i in range(31, len(rows)):
        np.add(rows[i - 31], rows[i - 3], out=rows[i])
    return rows[31:].T.copy(), rows[-31:].T.copy()


def _chunk_states(chunks):
    _, jump = _transitions()
    states = np.empty((chunks, 31), dtype=np.uint32)
    states[0] = GlibcRandom(-1)._state
    width = 1
    while width < chunks:
        pending = min(width, chunks - width)
        np.matmul(states[:pending], jump, out=states[width : width + pending])
        width *= 2
        if width < chunks:
            jump = jump @ jump
    return states


if triton is not None:

    @triton.jit
    def _random_words(States, Weights, Out, N, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
        program = tl.program_id(0)
        state = States + (program // (CHUNK // BLOCK)) * 31
        lane = tl.arange(0, BLOCK)
        local = (program % (CHUNK // BLOCK)) * BLOCK + lane
        value = tl.full((BLOCK,), 0, tl.uint32)
        for j in tl.static_range(31):
            w = tl.load(Weights + j * CHUNK + local).to(tl.uint32, bitcast=True)
            s = tl.load(state + j).to(tl.uint32, bitcast=True)
            value = value + w * s
        offset = program.to(tl.int64) * BLOCK + lane
        tl.store(Out + offset, (value >> 1).to(tl.int32), offset < N)


def random_raw_cuda(count, device):
    """Return count successive rand() values starting at FAST's seed of -1."""
    count = int(count)
    if count < 0:
        raise ValueError("count must be nonnegative")
    if triton is None:
        raise RuntimeError("FAST CUDA random generation requires Triton")
    out = torch.empty(count, dtype=torch.int32, device=device)
    if count == 0:
        return out
    weights, _ = _transitions()
    states = _chunk_states((count + _CHUNK - 1) // _CHUNK)
    with torch.cuda.device(out.device):
        w = torch.from_numpy(weights.view(np.int32)).to(out.device)
        s = torch.from_numpy(states.view(np.int32)).to(out.device)
        _random_words[(triton.cdiv(count, 256),)](s, w, out, count, _CHUNK, 256, num_warps=4)
    return out
