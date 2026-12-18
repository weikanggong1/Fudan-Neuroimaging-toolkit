"""Fused GPU statistics for FLIRT. The optimizer still sees every candidate."""

import os

import numpy as np
import torch

from .batched import BatchedAffineCost
from ._batched_cuda import _joint_kernel, _moments_kernel


class CudaSearchCost(BatchedAffineCost):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._graphs = {}
        self._stream = None
        self._pool = None
        self._tile = 2048
        self._tiled = not self.nmi and self.grid.shape[1] >= 500_000
        if self._tiled:
            lengths = self.bin_lengths.cpu().numpy()
            counts = (lengths + self._tile - 1) // self._tile
            ends = lengths.cumsum()
            repeated = np.repeat(ends, counts)
            starts = np.repeat(ends - lengths, counts) + self._tile * (
                np.arange(len(repeated)) - np.repeat(counts.cumsum() - counts, counts)
            )
            self._starts = torch.as_tensor(starts, device=self.device)
            self._ends = torch.as_tensor(repeated, device=self.device)
            self._counts = torch.as_tensor(counts, device=self.device)

    def _corratio(self, values, weights):
        if not self._tiled:
            return super()._corratio(values, weights)
        batch, size = values.shape
        tiles = len(self._starts)
        partial = values.new_empty(batch, 3, tiles)
        with torch.cuda.device(self.device):
            _moments_kernel[(tiles, batch)](
                values, weights, self.bin_sort_order, self._starts, self._ends, partial,
                size, tiles, self._tile, num_warps=8, enable_fp_fusion=False,
            )
        moments = torch.segment_reduce(
            partial.reshape(-1), "sum", lengths=self._counts.repeat(3 * batch),
            unsafe=True, initial=0,
        ).reshape(batch, 3, -1)
        return self._correlation_ratio_from_moments(*moments.unbind(dim=1))

    def _objective(self, coefficients):
        if not self.nmi:
            return self._corratio(*self._sample(coefficients))
        size = self.grid.shape[1]
        hist = torch.zeros((len(coefficients), (self.cost.bins + 1)**2),
                           device=self.device, dtype=torch.float64)
        with torch.cuda.device(self.device):
            _joint_kernel[((size + 255) // 256, len(coefficients))](
                self.grid, coefficients.contiguous(), self.moving_flat,
                self.upper, self.smooth, self.bin_offsets, self.cost.test_factor,
                self.cost.test_offset, hist, size, *self.moving.shape, self.cost.bins,
                256, moving_weight=self.moving_weight_flat if self.cost.weighted else None,
                reference_weight=self.cost.reference_weight_values if self.cost.weighted else None,
                num_warps=4, enable_fp_fusion=False,
            )
        return self._from_joint_histogram(hist)

    def _capture(self, size):
        # Keep live tensors outside the private pool. No graph-private
        # output survives replay, so all shapes can share one pool.
        inputs = torch.zeros((size, 3, 4), dtype=torch.float32, pin_memory=True)
        inputs[:, :3, :3] = torch.eye(3)
        params = torch.empty_like(inputs, device=self.device)
        costs = torch.empty(size, dtype=torch.float32, pin_memory=True)

        def run():
            params.copy_(inputs, non_blocking=True)
            costs.copy_(self._objective(params), non_blocking=True)

        run()  # Compile the first invocation before capture.
        self._stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=self._pool, capture_error_mode="thread_local")
        try:
            run()
        finally:
            graph.capture_end()
        if self._pool is None:
            self._pool = graph.pool()
        return graph, params, inputs.numpy(), costs.numpy()

    def host_costs(self, matrices):
        count = len(matrices)
        if count == 0:
            return np.empty(0, dtype=np.float32)
        size = 1 << (count - 1).bit_length()
        # Capture only small repeated searches. In particular the full
        # resolution image and exhaustive grid must not retain private pools.
        if (size * self.grid.shape[1] <= 4_000_000 and count <= 64
                and size <= self._chunk_size(self.max_batch_size)
                and not self.cost.weighted
                and "PYTORCH_NO_CUDA_MEMORY_CACHING" not in os.environ):
            if not np.isfinite(matrices).all():
                raise ValueError("affine candidates must contain only finite values")
            pull = (self.moving_sampling_inverse @ np.linalg.inv(matrices)
                    @ self.reference_sampling)
            with torch.cuda.device(self.device):
                if self._stream is None:
                    self._stream = torch.cuda.Stream(device=self.device)
                    self._stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(self._stream):
                    if size not in self._graphs:
                        self._graphs[size] = self._capture(size)
                    graph, _, inputs, costs = self._graphs[size]
                    inputs[:count] = pull[:, :3]
                    graph.replay()
                    self._stream.synchronize()
                    return costs[:count].copy()

        limit = self._chunk_size(self.max_batch_size)
        costs = []
        for start in range(0, len(matrices), limit):
            coefficients, _ = self._coefficients(matrices[start:start + limit])
            costs.append(self._objective(coefficients))
        return torch.cat(costs).cpu().numpy()
