"""Small FNIRT kernels. PyTorch owns storage, devices, streams and graph replay."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import sys
import threading



_SOURCE = r"""
// Passing weights by value eliminates even the small host->device copies
// during graph capture. Longer filters continue in the very same order.
struct Coefficients { double data[64]; };
#if __CUDA_ARCH__ >= 700 && (__CUDACC_VER_MAJOR__ >= 12 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7))
#define FNIRT_CONSTANT __grid_constant__
#else
#define FNIRT_CONSTANT
#endif
extern "C" __global__ void smooth_axis(
    const float* input, float* output, int n, int size, int stride,
    int first, int count, int resume, const FNIRT_CONSTANT Coefficients weights)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = (i / stride) % size;
    float sum = resume ? output[i] : 0.f;
    int low = max(0, -x-first), high = min(count, size-x-first);
    #pragma unroll 1
    for (int j = low; j < high; ++j) {
        // NEWIMAGE assigns back to float *after each* double multiply/add.
        double value = input[i + (first+j)*stride];
        sum = float(double(sum) + value * weights.data[j]);
    }
    output[i] = sum;
}

// The operations mirror topology._determinant. The module is built with
// contraction disabled so the nine float products round independently.
extern "C" __global__ void jacobian_corners(
    const float* gradient, float* checks, int nx, int ny, int nz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = (nx-1)*(ny-1)*(nz-1);
    if (idx >= n) return;
    int x = idx / ((ny-1)*(nz-1)), y = idx / (nz-1) % (ny-1), z = idx % (nz-1);
    int s = nx*ny*nz;
    const float* base = gradient + (x*ny+y)*nz+z;
    #pragma unroll 1
    for (int corner = 0; corner < 8; ++corner) {
        int dx = (corner == 1 || corner >= 5) ? ny*nz : 0;
        int dy = (corner == 2 || corner == 4 || corner >= 6) ? nz : 0;
        int dz = (corner == 3 || corner == 4 || corner == 5 || corner == 7);
        const float *u = base + dy + dz, *v = base + s + dx + dz;
        const float *w = base + 2*s + dx + dy;
        float a=u[0], b=v[0], c=w[0], d=u[3*s], e=v[3*s], f=w[3*s];
        float g=u[6*s], h=v[6*s], i=w[6*s];
        checks[corner*n+idx] = a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g);
    }
}

// Check each cube in parallel, before writing any gradients. A set bit in
// groups identifies 32 possibly active cubes in the serial traversal.
extern "C" __global__ void mark_corners(
    const float* checks, unsigned char* corners, unsigned* groups,
    int nx, int ny, int nz, float lo, float hi)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nx * ny * nz;
    if (i >= n) return;
    unsigned mask = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float value = checks[j*n+i];
        if (value < lo || value > hi) mask |= 1u << j;
    }
    int x = i / (ny*nz), y = (i / nz) % ny, z = i % nz;
    int index = (z*ny+y)*nx+x;
    corners[index] = mask;
    if (mask) atomicOr(groups + (index >> 10), 1u << ((index >> 5) & 31));
}

__device__ inline double det3(double a, double b, double c, double d,
                              double e, double f, double g, double h, double i)
{
    return a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g);
}

// Multiple corners can update the same gradient. Keep z/y/x/corner order
// and use the updated matrix for the next active corner.
extern "C" __global__ void limit_corners(
    float* grad, const unsigned char* corners, const unsigned* groups,
    int nx, int ny, int nz, double lo, double hi)
{
    const int n = (nx-1)*(ny-1)*(nz-1), s = nx*ny*nz;
    for (int base = 0; base < n; base += 1024) {
        for (unsigned bits = groups[base >> 10]; bits; bits &= bits-1) {
            int first = base + (__ffs(bits)-1)*32;
            for (int k = first; k < min(first+32,n); ++k) {
                for (unsigned mask = corners[k]; mask; mask &= mask-1) {
                    int corner = __ffs(mask)-1;
                    int x = k % (nx-1), y = k/(nx-1) % (ny-1), z = k/((nx-1)*(ny-1));
                    int dx = (corner == 1 || corner >= 5) ? ny*nz : 0;
                    int dy = (corner == 2 || corner == 4 || corner >= 6) ? nz : 0;
                    int dz = (corner == 3 || corner == 4 || corner == 5 || corner == 7);
                    int p = (x*ny+y)*nz+z;
                    float *u = grad + p + dy + dz, *v = grad + s + p + dx + dz;
                    float *w = grad + 2*s + p + dx + dy;
                    double a=u[0], b=v[0], c=w[0], d=u[3*s], e=v[3*s], f=w[3*s];
                    double g=u[6*s], h=v[6*s], i=w[6*s];
                    double det = det3(a,b,c,d,e,f,g,h,i);
                    float alpha = 0.f;
                    #pragma unroll 1
                    for (int step = 0; step < 10 && (det < lo || det > hi); ++step) {
                        alpha = fminf(alpha + .1f, 1.f);
                        double r = 1.f-alpha;
                        det = det3(r*a+alpha,r*b,r*c,r*d,r*e+alpha,r*f,r*g,r*h,r*i+alpha);
                    }
                    alpha = fminf(alpha + .1f, 1.f);
                    double r = 1.f-alpha;
                    u[0] = r*a+alpha; v[0] = r*b; w[0] = r*c;
                    u[3*s] = r*d; v[3*s] = r*e+alpha; w[3*s] = r*f;
                    u[6*s] = r*g; v[6*s] = r*h; w[6*s] = r*i+alpha;
                }
            }
        }
    }
}
"""


class CudaUnavailable(ImportError):
    """The optional runtime compiler or driver is absent or incompatible."""


def _nvrtc():
    # PyTorch bundles NVRTC either beside torch or in the nvidia namespace.
    # Some Conda installs only have versioned sonames.
    from importlib.util import find_spec
    root = Path(find_spec("torch").origin).parent
    paths = [root/"lib", root.parent/"nvidia"/"cuda_nvrtc"/"lib",
             root.parent/"nvidia"/"cu13"/"lib", Path(sys.prefix)/"lib"]
    names = [str(p) for d in paths for p in d.glob("libnvrtc.so*")]
    for name in names + ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2"]:
        try:
            return ct.CDLL(name)
        except OSError:
            pass
    raise CudaUnavailable("NVRTC not found")


def _check(code, action):
    if code:
        raise RuntimeError(f"FNIRT {action} failed (CUDA code {code})")


@lru_cache(maxsize=None)
def _compile(major, minor):
    from ._registration_cuda import SOURCE

    compiler = _nvrtc()
    if not hasattr(compiler, "nvrtcGetCUBIN"):
        raise CudaUnavailable("NVRTC cannot generate binary kernels")
    program = ct.c_void_p()
    source = (_SOURCE + "\n" + SOURCE).encode()
    _check(compiler.nvrtcCreateProgram(ct.byref(program), source, b"fnirt.cu",
                                      0, None, None), "nvrtcCreateProgram")
    try:
        opts = (ct.c_char_p * 3)(b"--std=c++14", b"--fmad=false",
                                 f"--gpu-architecture=sm_{major}{minor}".encode())
        code = compiler.nvrtcCompileProgram(program, len(opts), opts)
        size = ct.c_size_t()
        if code:
            compiler.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            compiler.nvrtcGetProgramLog(program, log)
            if code in (5, 7):  # unsupported GPU architecture / missing builtins
                raise CudaUnavailable(log.value.decode())
            raise RuntimeError(f"FNIRT NVRTC error {code}: {log.value.decode()}")
        _check(compiler.nvrtcGetCUBINSize(program, ct.byref(size)), "nvrtcGetCUBINSize")
        binary = ct.create_string_buffer(size.value)
        _check(compiler.nvrtcGetCUBIN(program, binary), "nvrtcGetCUBIN")
        return binary
    finally:
        compiler.nvrtcDestroyProgram(ct.byref(program))


_lock = threading.Lock()
_modules = {}


def _module(device):
    import torch
    # One process-local module per PyTorch primary context. Lock only during
    # initialization, not during a PCG step or graph capture.
    key = os.getpid(), device.index
    if key not in _modules:
        with _lock, torch.cuda.device(device):
            if key not in _modules:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Warm up FNIRT CUDA kernels before graph capture")
                try:
                    # Querying the device is not sufficient to bind a primary
                    # context in a fresh thread. Initialize it through torch.
                    torch.empty(1, device=device).zero_()
                    driver = ct.CDLL("libcuda.so.1")
                    binary = _compile(*torch.cuda.get_device_capability(device))
                except (CudaUnavailable, OSError):
                    _modules[key] = None
                else:
                    module = ct.c_void_p()
                    _check(driver.cuModuleLoadData(ct.byref(module), binary), "cuModuleLoadData")
                    _modules[key] = driver, module, {}
    return _modules[key]


def available(device):
    import torch
    device = torch.device(device)
    if device.type != "cuda":
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _module(device) is not None


def _dim3(value):
    xyz = (value,) if isinstance(value, int) else tuple(value)
    if not 1 <= len(xyz) <= 3 or min(xyz) < 1:
        raise ValueError("Expected one to three positive launch dimensions")
    return (*xyz, *((1,) * (3-len(xyz))))


def _argument(value):
    import torch
    if isinstance(value, torch.Tensor):
        return ct.c_void_p(value.data_ptr())
    if isinstance(value, int):
        if not -(1 << 31) <= value < (1 << 31):
            raise OverflowError("FNIRT kernel argument exceeds int32")
        return ct.c_int(value)
    if isinstance(value, float):
        return ct.c_float(value)
    return value  # explicit ctypes scalar or by-value struct


def launch(name, grid, block, *args, shared=0):
    import torch
    tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
    device = tensors[0].device
    if device.type != "cuda" or any(arg.device != device for arg in tensors):
        raise ValueError("FNIRT kernels require tensors on one CUDA device")
    state = _module(device)
    if state is None:
        raise CudaUnavailable("FNIRT CUDA module unavailable")
    driver, module, functions = state
    values = [_argument(arg) for arg in args]
    params = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
    with torch.cuda.device(device):
        if name not in functions:
            handle = ct.c_void_p()
            _check(driver.cuModuleGetFunction(ct.byref(handle), module, name.encode()), name)
            functions[name] = handle
        stream = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        _check(driver.cuLaunchKernel(functions[name], *_dim3(grid), *_dim3(block),
                                     shared, stream, params, None), name)


def gaussian_blur_cuda(volume, kernels):
    """Apply ordered Gaussian filters without CPU scalar reads or GPU copies of weights."""
    import torch
    if not volume.is_cuda or volume.dtype != torch.float32 or volume.ndim != 5:
        raise ValueError("FNIRT fused smoothing requires a CUDA float32 [N,C,X,Y,Z] volume")
    result = volume.contiguous()
    n = result.numel()
    if not n:
        return result
    for dim, kernel in enumerate(kernels, 2):
        output = torch.empty_like(result)
        for start in range(0, len(kernel), 64):
            chunk = kernel[start:start+64]
            launch("smooth_axis", (n+255)//256, 256, result, output, n, result.shape[dim],
                   result.stride(dim), start-len(kernel)//2, len(chunk), int(start != 0),
                   (ct.c_double * 64)(*chunk))
        result = output
    return result


def limit_gradient_serial_cuda(gradient, jacobians, minimum, maximum):
    """Use fixed-size buffers so filtering itself never synchronizes with the host."""
    import torch
    if (not gradient.is_cuda or gradient.device != jacobians.device or
            gradient.dtype != torch.float32 or jacobians.dtype != torch.float32):
        raise ValueError("FNIRT topology limiter requires CUDA float32 tensors on one device")
    if (gradient.ndim != 4 or gradient.shape[0] != 9 or
            jacobians.shape != (8, *(d-1 for d in gradient.shape[1:]))):
        raise ValueError("Expected gradient [9,X,Y,Z] and Jacobians [8,X-1,Y-1,Z-1]")
    gradient = gradient.contiguous()
    n = jacobians.numel() // 8
    if not n:
        return gradient
    if gradient.numel() >= (1 << 31):
        raise OverflowError("FNIRT topology volume exceeds int32 indexing")
    corners = torch.empty(n, dtype=torch.uint8, device=gradient.device)
    groups = torch.zeros((n+1023)//1024, dtype=torch.int32, device=gradient.device)
    launch("mark_corners", (n+255)//256, 256, jacobians.contiguous(), corners, groups,
           *jacobians.shape[1:], float(minimum), float(maximum))
    launch("limit_corners", 1, 1, gradient, corners, groups, *gradient.shape[1:],
           ct.c_double(minimum), ct.c_double(maximum))
    return gradient
