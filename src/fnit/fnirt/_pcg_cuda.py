"""Replay the matrix-free PCG update for a single, fixed FNIRT LM system."""

from __future__ import annotations

import threading

import torch

from .optimizer import PCGReport


_capture_lock = threading.Lock()
_context = threading.local()


def _replay_context(device):
    # Each worker owns a stream and an allocator pool per GPU. Every solve
    # finishes synchronously and no graph-private output escapes, so the
    # next solve can safely reuse its predecessor's temporary storage.
    if not hasattr(_context, "devices"):
        _context.devices = {}
    if device not in _context.devices:
        stream = torch.cuda.Stream(device=device)
        # A bare graph_pool_handle has no live owner after a solve. Retain a
        # tiny anchor graph so the allocator can reuse the same private pool
        # without retaining a Hessian, input, or any replayable solver state.
        owner = torch.cuda.CUDAGraph()
        with _capture_lock, torch.cuda.stream(stream):
            owner.capture_begin(capture_error_mode="thread_local")
            try:
                torch.zeros(1, device=device)
            finally:
                owner.capture_end()
        _context.devices[device] = (stream, owner)
    return _context.devices[device]


def _advance(matvec, solution, residual, direction, rz, inverse, norm, status, tolerance, residual_scale=None):
    """One PCG step on fixed storage. Freeze the first stopping point.

    Status contains the accepted iteration count, relative residual and a
    running flag. The double comparison reproduces Python's float comparison
    even when the original residual norm is computed in float32.
    """
    product = matvec(direction)
    denominator = torch.dot(direction, product)
    update = (status[2] != 0) & torch.isfinite(denominator) & (denominator > 0)
    alpha = rz / denominator
    torch.where(update, solution + alpha * direction, solution, out=solution)
    torch.where(update, residual - alpha * product, residual, out=residual)
    measured = residual if residual_scale is None else residual * residual_scale
    relative = (torch.linalg.vector_norm(measured) / norm).double()
    status[0].add_(update)
    torch.where(update, relative, status[1], out=status[1])
    running = update & ~(relative <= tolerance)
    status[2].copy_(running)

    # These operations use exactly the eager PCG expression ordering. Keep
    # the previous direction if stopped, so later queued matvecs never see
    # an invalid direction produced by a rejected denominator.
    preconditioned = inverse * residual
    new_rz = torch.dot(residual, preconditioned)
    beta = new_rz / rz.clamp_min(torch.finfo(residual.dtype).tiny)
    torch.where(running, preconditioned + beta * direction, direction, out=direction)
    rz.copy_(new_rz)


def finish_pcg(matvec, solution, residual, direction, rz, inverse, norm,
               completed, relative, tolerance, maximum, *, residual_scale=None):
    """Capture once per solve; never retain an old Hessian across LM attempts."""
    device = solution.device
    with torch.cuda.device(device):
        stream, owner = _replay_context(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            status = torch.tensor([completed, relative, 1.0], dtype=torch.float64, device=device)
            host = torch.empty(3, dtype=torch.float64, device="cpu", pin_memory=True)

            def step():
                _advance(matvec, solution, residual, direction, rz, inverse, norm, status, tolerance, residual_scale)

            def check():
                host.copy_(status, non_blocking=True)
                stream.synchronize()
                iterations, residual_norm, running = host.tolist()
                if not running or iterations == maximum:
                    return PCGReport(int(iterations), residual_norm <= tolerance, residual_norm)
                return None

            # This is a real iteration on the capture stream. A short solve
            # can end here before any graph is allocated.
            step()
            report = check()
            if report is not None:
                return solution, report

            graph = torch.cuda.CUDAGraph()
            with _capture_lock:
                graph.capture_begin(pool=owner.pool(), capture_error_mode="thread_local")
                try:
                    step()
                finally:
                    graph.capture_end()

            # The stream is synchronized only at group boundaries. At most
            # three speculative replays follow the logical end of the solve.
            for start in range(completed + 1, maximum, 4):
                for _ in range(min(4, maximum - start)):
                    graph.replay()
                report = check()
                if report is not None:
                    return solution, report
    raise RuntimeError("PCG replay did not reach a stopping condition")
