"""One CUDA graph for a fixed-size operation, owned by one EDDY call."""
from __future__ import annotations

import threading

import torch


_capture_lock = threading.Lock()
_local = threading.local()


def _capture_stream(device):
    # cuBLAS caches workspace per stream. Only the stream survives the run.
    if not hasattr(_local, "streams"):
        _local.streams = {}
    if device not in _local.streams:
        _local.streams[device] = torch.cuda.Stream(device=device)
    return _local.streams[device]


class Replay:
    """Capture only tensor operations. Never retain state between subjects.

    The caller replaces each mutable input via copy_ before replay and consumes
    the outputs on the same stream before replaying again. Persistent tensors
    read by the function must be kept alive by the caller.
    """

    def __init__(self, fn, *inputs):
        self.buffers = tuple(x.contiguous().clone() for x in inputs)
        device = inputs[0].device
        stream = _capture_stream(device)
        parent = torch.cuda.current_stream(device)
        stream.wait_stream(parent)
        graph = torch.cuda.CUDAGraph()
        with _capture_lock, torch.cuda.stream(stream):
            # Initialise library handles on the capture stream.
            fn(*self.buffers)
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self.outputs = fn(*self.buffers)
            finally:
                graph.capture_end()
        parent.wait_stream(stream)
        self.graph = graph

    def __call__(self, *values):
        if len(values) != len(self.buffers):
            raise ValueError("Incorrect number of CUDA graph inputs")
        for dst, src in zip(self.buffers, values):
            if src is not None:
                dst.copy_(src)
        self.graph.replay()
        return self.outputs
