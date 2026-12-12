"""Opt-in CUDA MCFLIRT. PyTorch owns all buffers and the current stream."""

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
    raise RuntimeError("fast_cuda requires the CUDA NVRTC runtime (libnvrtc.so)")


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


class CudaSeries:
    """Reuse radiological T,X,Y,Z data and per-frame statistics across both passes."""

    def __init__(self, image, data, device):
        if device.type != "cuda":
            raise ValueError("fast_cuda=True requires a CUDA device")
        if data.nbytes > 4*1024**3 or data.shape[3] > 65535:
            raise ValueError("fast_cuda supports up to 4 GiB float32 and 65535 frames")
        self.image = image
        self.spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
        self.flip = np.linalg.det(image.affine[:3, :3]) > 0
        self.data = torch.as_tensor(np.ascontiguousarray(data.transpose(3, 2, 1, 0)),
                                    device=device).permute(0, 3, 2, 1)
        if self.flip:
            self.data = self.data.flip(1)
        self.data = self.data.contiguous()
        self.batch = max(1, 128*1024**2 // (4*self.data[0].numel()))
        self.centres = torch.cat([_centres(chunk, self.spacing)
                                  for chunk in self.data.split(self.batch)])
        self.background = None

    def estimate(self, target, reference_index, stages, stage_iterations):
        from .core import _isotropic_reference

        array = np.asarray(target.dataobj, dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError("reference must contain only finite values")
        device = self.data.device
        reference = torch.as_tensor(np.ascontiguousarray(array), device=device)
        if np.linalg.det(target.affine[:3, :3]) > 0:
            reference = reference.flip(0)
        sizes = tuple(float(v) for v in target.header.get_zooms()[:3])
        frames = len(self.data)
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
            geometry = _geometry(self.data, ref, self.spacing, scale)
            blocks = 2 if stage == 0 else frames
            workspace = (blocks, 10+ref.shape[0], *ref.shape[1:])
            if np.prod(workspace, dtype=np.int64) > 1024**3:
                raise ValueError("fast_cuda NCC workspace exceeds 4 GiB")
            scratch = torch.empty(workspace, device=device, dtype=torch.float32)
            _launch("fit", blocks, 1, self.data, ref, self.centres, geometry,
                    fitted, scratch, counts[stage], frames, reference_index,
                    stage, int(stage_iterations[stage]))
            del scratch
        matrices[:, :3] = fitted
        evaluations = counts.cpu().numpy()
        if (evaluations < 0).any():
            raise RuntimeError("MCFLIRT line search did not bracket a minimum")
        return matrices.cpu().numpy(), int(evaluations.sum())

    def linear(self, reference, matrices, *, mean=False):
        """Resample in acquisition order, with a bounded output buffer on CUDA."""
        frames, nx, ny, nz = self.data.shape
        if self.background is None:
            self.background = torch.cat([_background(chunk) for chunk in self.data.split(self.batch)])
        target_sizes = np.asarray(reference.header.get_zooms()[:3], dtype=np.float64)
        pull = np.diag([*(1/self.spacing), 1]) @ np.linalg.inv(matrices)
        pull = (pull @ np.diag([*target_sizes, 1]))[:, :3]
        coeff = torch.as_tensor(np.ascontiguousarray(pull, dtype=np.float32), device=self.data.device)
        flip = np.linalg.det(reference.affine[:3, :3]) > 0
        header = reference.header.copy()
        header.set_data_dtype(np.float32)
        if mean:
            total = torch.zeros_like(self.data[0])
        else:
            output = np.empty((nx, ny, nz, frames), dtype=np.float32, order="F")
        for start in range(0, frames, self.batch):
            indices = slice(start, start+self.batch)
            chunk = self.data[indices]
            values = torch.empty_like(chunk)
            _launch("resample", (nx*nz+255)//256, len(chunk), chunk, coeff[indices],
                    self.background[indices], values, nx, ny, nz)
            if flip:
                values = values.flip(1)
            if mean:
                for frame in values:
                    total.add_(frame)
            else:
                output[..., indices] = values.permute(0, 3, 2, 1).contiguous().cpu().numpy().T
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
