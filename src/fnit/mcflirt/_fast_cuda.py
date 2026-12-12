"""CUDA MCFLIRT. PyTorch owns all buffers and the current stream."""

import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch

from ._motion_kernels import SOURCE


def _nvrtc():
    # Conda's 11.8 runtime only installs the versioned .so. PyTorch pip
    # packages may install NVRTC beside torch, outside the loader's path.
    roots = (Path(sys.prefix)/"lib", Path(torch.__file__).parent/"lib",
             Path(torch.__file__).parents[1]/"nvidia"/"cuda_nvrtc"/"lib")
    libraries = [str(path) for root in roots for path in root.glob("libnvrtc.so*")]
    for name in libraries + [find_library("nvrtc"), "libnvrtc.so"]:
        if name:
            try:
                return ct.CDLL(name)
            except OSError:
                continue
    raise RuntimeError("MCFLIRT requires the CUDA NVRTC runtime (libnvrtc.so)")


def _check(code, action):
    if code:
        raise RuntimeError(f"MCFLIRT {action} failed with code {code}")


def _compile(major, minor):
    compiler = _nvrtc()
    program = ct.c_void_p()
    _check(compiler.nvrtcCreateProgram(ct.byref(program), SOURCE.encode(), b"mcflirt.cu",
                                      0, None, None), "nvrtcCreateProgram")
    try:
        options = (ct.c_char_p * 3)(b"--std=c++14", b"--fmad=false",
                                    f"--gpu-architecture=sm_{major}{minor}".encode())
        code = compiler.nvrtcCompileProgram(program, len(options), options)
        size = ct.c_size_t()
        if code:
            compiler.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            compiler.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"MCFLIRT NVRTC error {code}: {log.value.decode()}")
        _check(compiler.nvrtcGetCUBINSize(program, ct.byref(size)), "nvrtcGetCUBINSize")
        data = ct.create_string_buffer(size.value)
        _check(compiler.nvrtcGetCUBIN(program, data), "nvrtcGetCUBIN")
        return data
    finally:
        compiler.nvrtcDestroyProgram(ct.byref(program))


@lru_cache(maxsize=None)
def _kernels(device):
    # Called under torch.cuda.device, after PyTorch created the primary context.
    driver = ct.CDLL("libcuda.so.1")
    code = _compile(*torch.cuda.get_device_capability(device))
    module = ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module), code), "cuModuleLoadData")
    functions = {}
    for name in ("fit", "resample"):
        function = ct.c_void_p()
        _check(driver.cuModuleGetFunction(ct.byref(function), module, name.encode()), name)
        functions[name] = function
    return driver, functions


def _launch(name, blocks, batches, *args):
    device = args[0].device
    if any(isinstance(a, torch.Tensor) and (a.device != device or not a.is_contiguous())
           for a in args):
        raise ValueError("MCFLIRT kernels require contiguous tensors on the same CUDA device")
    with torch.cuda.device(device):
        driver, functions = _kernels(device)
        values = [ct.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor)
                  else ct.c_int(int(a)) for a in args]
        params = (ct.c_void_p * len(values))(*(ct.addressof(a) for a in values))
        stream = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        _check(driver.cuLaunchKernel(functions[name], blocks, batches, 1, 256, 1, 1,
                                     0, stream, params, None), name)


def _geometry(data, reference, spacing, scale):
    # Six int32 dimensions, four float64 scales, six float32 boundaries.
    # The first 24 bytes are naturally aligned for Geometry::spacing.
    dims = np.array([*data.shape[1:], *reference.shape], dtype=np.int32)
    sizes = np.array([*spacing, scale], dtype=np.float64)
    edges = np.array([*(dims[:3]-1.0001), *(1./spacing)], dtype=np.float32)
    packed = np.concatenate([x.view(np.uint8) for x in (dims, sizes, edges)])
    return torch.as_tensor(packed, device=data.device)


def _centres(frames, spacing):
    # Same minimum subtraction, marginals and double accumulation as
    # _centre_of_gravity. Bound the lifetime of the FP64 scratch.
    values = frames.double() - frames.amin((1, 2, 3))[:, None, None, None].double()
    total = values.sum((1, 2, 3))
    total = torch.where(total.abs()<1.e-5, torch.ones_like(total), total)
    positions = []
    for axis, step in enumerate(spacing, 1):
        loc = torch.arange(frames.shape[axis], dtype=torch.double, device=frames.device)
        marginal = values.sum(tuple(i for i in (1, 2, 3) if i != axis))
        positions.append((marginal*loc).sum(1)/total*step)
    return torch.stack(positions, dim=1)


def _background(data):
    # Batched _edge_background, including overlapping faces of tiny inputs.
    _, nx, ny, nz = data.shape
    ex, ey, ez = min(2, nx-1), min(2, ny-1), min(2, nz-1)
    faces = (data[:, ex:nx-ex, ey:ny-ey, :ez], data[:, ex:nx-ex, ey:ny-ey, nz-ez:],
             data[:, ex:nx-ex, :ey, :], data[:, ex:nx-ex, ny-ey:, :],
             data[:, :ex, :, :], data[:, nx-ex:, :, :])
    edges = torch.cat([f.flatten(1) for f in faces], dim=1)
    return edges.kthvalue(edges.shape[1]//10+1, dim=1).values


# Per allocation budgets. The full time axis need not fit on the device.
_SERIES_BYTES = 4 * 1024**3
_NCC_BYTES = 4 * 1024**3


def _frame_ranges(frames, capacity, anchor=-1):
    """Start in the anchor chunk, then follow each independent temporal chain."""
    pivot = max(0, anchor) // capacity * capacity
    for start in range(pivot, frames, capacity):
        yield start, min(start + capacity, frames)
    for start in range(pivot - capacity, -1, -capacity):
        yield start, start + capacity


class CudaSeries:
    """Reuse radiological T,X,Y,Z data and per-frame statistics across both passes."""

    def __init__(self, image, data, device):
        if device.type != "cuda":
            raise ValueError("CudaSeries requires a CUDA device")
        self.image = image
        self.device = torch.empty(0, device=device).device
        self.source = data
        self.frames = data.shape[-1]
        self.spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
        self.flip = np.linalg.det(image.affine[:3, :3]) > 0
        frame_bytes = data.nbytes // self.frames
        free, _ = torch.cuda.mem_get_info(self.device)
        self.capacity = min(self.frames, max(1, min(_SERIES_BYTES, free//4) // frame_bytes))
        # Grid.y is a batch index only for the final trilinear sampler.
        self.batch = min(65535, self.capacity, max(1, 128*1024**2 // frame_bytes))
        self.data = self._upload(0, self.frames) if self.capacity == self.frames else None
        self.centres = torch.cat([_centres(self._chunk(i, j), self.spacing)
                                  for i, j in _frame_ranges(self.frames, self.batch)])
        self.background = None

    def _upload(self, start, stop):
        values = self.source[..., start:stop].transpose(3, 2, 1, 0)
        chunk = torch.as_tensor(np.ascontiguousarray(values), device=self.device).permute(0, 3, 2, 1)
        if self.flip:
            chunk = chunk.flip(1)
        return chunk.contiguous()

    def _chunk(self, start, stop):
        if self.data is not None:
            return self.data[start:stop]
        return self._upload(start, stop)

    def estimate(self, target, reference_index, stages, stage_iterations):
        from .core import _isotropic_reference

        array = np.asarray(target.dataobj, dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError("reference must contain only finite values")
        device = self.device
        reference = torch.as_tensor(np.ascontiguousarray(array), device=device)
        if np.linalg.det(target.affine[:3, :3]) > 0:
            reference = reference.flip(0)
        sizes = tuple(float(v) for v in target.header.get_zooms()[:3])
        frames = self.frames
        matrices = torch.eye(4, dtype=torch.float64, device=device).repeat(frames, 1, 1)
        fitted = matrices[:, :3].contiguous()
        counts = torch.zeros((3, frames), dtype=torch.int32, device=device)
        scales = {}
        for stage, scale in enumerate((8., 4., 4.)[:stages]):
            if not stage_iterations[stage]:
                continue
            if scale not in scales:
                scales[scale] = _isotropic_reference(reference, sizes, scale).contiguous()
            ref = scales[scale]
            per_block = (10 + ref.shape[0], *ref.shape[1:])
            block_bytes = int(np.prod(per_block)) * 4
            # Coarse fitting always has two directional CTAs. Fine scales
            # launch one per frame and can split independently of data residency.
            capacity = self.capacity
            if stage:
                capacity = min(capacity, max(1, _NCC_BYTES // block_bytes))
            blocks = capacity if stage else 2
            if blocks * block_bytes > _NCC_BYTES:
                raise ValueError("one MCFLIRT NCC fitting step exceeds its workspace budget")
            scratch = torch.empty((blocks, *per_block), device=device, dtype=torch.float32)
            geometry = None
            anchor = -1 if stage else reference_index
            for first, stop in _frame_ranges(frames, capacity, anchor):
                chunk = self._chunk(first, stop)
                if geometry is None:
                    geometry = _geometry(chunk, ref, self.spacing, scale)
                _launch("fit", stop-first if stage else 2, 1, chunk, ref, self.centres,
                        geometry, fitted, scratch, counts[stage], frames, reference_index,
                        stage, int(stage_iterations[stage]), first, stop)
                del chunk
            del scratch
        matrices[:, :3] = fitted
        evaluations = counts.cpu().numpy()
        if (evaluations < 0).any():
            raise RuntimeError("MCFLIRT line search did not bracket a minimum")
        return matrices.cpu().numpy(), int(evaluations.sum())

    def linear(self, reference, matrices, *, mean=False):
        """Resample in acquisition order, with a bounded output buffer on CUDA."""
        nx, ny, nz, frames = self.source.shape
        background = self.background
        if background is None:
            background = torch.empty(frames, dtype=torch.float32, device=self.device)
        target_sizes = np.asarray(reference.header.get_zooms()[:3], dtype=np.float64)
        pull = np.diag([*(1/self.spacing), 1]) @ np.linalg.inv(matrices)
        pull = (pull @ np.diag([*target_sizes, 1]))[:, :3]
        coeff = torch.as_tensor(np.ascontiguousarray(pull, dtype=np.float32), device=self.device)
        flip = np.linalg.det(reference.affine[:3, :3]) > 0
        header = reference.header.copy()
        header.set_data_dtype(np.float32)
        if mean:
            total = torch.zeros((nx, ny, nz), dtype=torch.float32, device=self.device)
        else:
            output = np.empty((nx, ny, nz, frames), dtype=np.float32, order="F")
        for start, stop in _frame_ranges(frames, self.batch):
            indices = slice(start, stop)
            chunk = self._chunk(start, stop)
            if self.background is None:
                background[indices] = _background(chunk)
            values = torch.empty_like(chunk)
            _launch("resample", (nx*nz+255)//256, len(chunk), chunk, coeff[indices],
                    background[indices], values, nx, ny, nz)
            if flip:
                values = values.flip(1)
            if mean:
                for frame in values:
                    total.add_(frame)
            else:
                output[..., indices] = values.permute(0, 3, 2, 1).contiguous().cpu().numpy().T
            del chunk, values
        self.background = background
        if mean:
            output = total.cpu().numpy()
            np.divide(output, np.float32(frames), out=output)
            return nib.Nifti1Image(output, reference.affine, header)
        result = nib.Nifti1Image(output, reference.affine, header)
        result.header.set_zooms((*target_sizes, self.image.header.get_zooms()[3]))
        result.header.set_xyzt_units(xyz=reference.header.get_xyzt_units()[0],
                                    t=self.image.header.get_xyzt_units()[1])
        result.set_qform(reference.affine, code=int(reference.header["qform_code"]))
        result.set_sform(reference.affine, code=int(reference.header["sform_code"]))
        return result
