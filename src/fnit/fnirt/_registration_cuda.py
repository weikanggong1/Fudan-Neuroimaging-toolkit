"""Small CUDA kernels for FNIRT sampling and symmetric normal products.

Compiled together with the Gaussian and topology operators to avoid launching
a separate compiler for each image shape and solver variant.
"""



SOURCE = r"""

// Fixed indices are integral voxel centres. Subtract world points in
// double precision and round only the final millimetre displacement.
struct FNIRTWorldGrids { double matrix[24]; };
extern "C" __global__ void fnirt_pull_ras(
    const float *source, float *out, int n, int ny, int nz,
    const FNIRTWorldGrids grids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int x = i / (ny*nz), y = i / nz % ny, z = i % nz;
    const double u = source[i], v = source[n+i], w = source[2*n+i];
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const double *a = grids.matrix + 4*axis;
        const double *b = a + 12;
        const double moving = u*a[0] + v*a[1] + w*a[2] + a[3];
        const double fixed = x*b[0] + y*b[1] + z*b[2] + b[3];
        out[axis*n + i] = float(moving - fixed);
    }
}
__device__ __forceinline__ float voxel_at(
    const float *image, int x, int y, int z,
    int nx, int ny, int nz, int sx, int sy, int sz) {
    if ((unsigned)x >= (unsigned)nx || (unsigned)y >= (unsigned)ny ||
        (unsigned)z >= (unsigned)nz) return 0.f;
    return image[x*sx + y*sy + z*sz];
}

// The cubic basis has at most seven intersecting translates per axis.
// Keep six independent tensor products in registers along each line.
extern "C" __global__ void gram_axis(
    const double *src, double *dst, const double *gram, int size, int stride,
    int n, int axis, double mixed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = (i / stride) % size;
    const int start = max(-row, -3), stop = min(size-row-1, 3);
    double xx=0., yy=0., zz=0., xy=0., xz=0., yz=0.;
    for (int off=start; off<=stop; ++off) {
        int k = i + off * stride;
        int idx = row*size + (row+off);
        const double g0 = gram[idx], g1 = gram[idx + size*size], g2 = gram[idx + 2*size*size];
        if (axis == 0) {
            xx = __fma_rn(g2, src[k], xx);
            yy = __fma_rn(g0, src[k], yy);
            xy = __fma_rn(g1, src[k], xy);
        } else if (axis == 1) {
            xx = __fma_rn(g0, src[k], xx);
            yy = __fma_rn(g2, src[k+n], yy);
            zz = __fma_rn(g0, src[k+n], zz);
            xy = __fma_rn(g1, src[k+2*n], xy);
            xz = __fma_rn(g0, src[k+2*n], xz);
            yz = __fma_rn(g1, src[k+n], yz);
        } else {
            xx = __fma_rn(g0, src[k], xx);
            yy = __fma_rn(g0, src[k+n], yy);
            zz = __fma_rn(g2, src[k+2*n], zz);
            xy = __fma_rn(g0, src[k+3*n], xy);
            xz = __fma_rn(g1, src[k+4*n], xz);
            yz = __fma_rn(g1, src[k+5*n], yz);
        }
    }
    if (axis == 0) {
        dst[i] = xx; dst[i+n] = yy; dst[i+2*n] = xy;
    } else if (axis == 1) {
        dst[i] = xx; dst[i+n] = yy; dst[i+2*n] = zz;
        dst[i+3*n] = xy; dst[i+4*n] = xz; dst[i+5*n] = yz;
    } else {
        dst[i] = xx + yy + zz + mixed*xy + mixed*xz + mixed*yz;
    }
}

extern "C" __global__ void fnirt_sample(
    const float *image, const float *points, float *values, bool *valid,
    float *gradient, int n, int nx, int ny, int nz, int sx, int sy, int sz, int diff, int retain) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = points[i], y = points[n+i], z = points[2*n+i];
    const bool inside = x >= -1.e-8f && x <= nx-1 + 1.e-8f &&
                        y >= -1.e-8f && y <= ny-1 + 1.e-8f &&
                        z >= -1.e-8f && z <= nz-1 + 1.e-8f;
    const float scale = (inside || retain) ? 1.f : 0.f;
    const int ix = __float2int_rd(x), iy = __float2int_rd(y), iz = __float2int_rd(z);
    const float wx = x-ix, wy = y-iy, wz = z-iz;
    #define VOXEL(X,Y,Z) voxel_at(image,ix+(X),iy+(Y),iz+(Z),nx,ny,nz,sx,sy,sz)
    const float a = VOXEL(0,0,0), b = VOXEL(0,0,1);
    const float c = VOXEL(0,1,0), d = VOXEL(0,1,1);
    const float e = VOXEL(1,0,0), f = VOXEL(1,0,1);
    const float g = VOXEL(1,1,0), h = VOXEL(1,1,1);
    #undef VOXEL
    valid[i] = inside;
    if (!diff) {
        const float u = a + (e-a)*wx, v = c + (g-c)*wx;
        const float s = b + (f-b)*wx, t = d + (h-d)*wx;
        const float low = u + (v-u)*wy, high = s + (t-s)*wy;
        values[i] = (low + (high-low)*wz)*scale;
        return;
    }
    // The derivative interpolator narrows partial sums to float before
    // combining planes. Only the left x term is evaluated in double.
    const double left = 1. - wx;
    const float low = left*((1.f-wy)*a + wy*c) + wx*((1.f-wy)*e + wy*g);
    const float high = left*((1.f-wy)*b + wy*d) + wx*((1.f-wy)*f + wy*h);
    values[i] = ((1.f-wz)*low + wz*high)*scale;
    const float u = (1.f-wz)*a + wz*b, v = (1.f-wz)*c + wz*d;
    const float s = (1.f-wz)*e + wz*f, t = (1.f-wz)*g + wz*h;
    gradient[i] = ((1.f-wy)*(s-u) + wy*(t-v))*scale;
    gradient[n+i] = float(left*(v-u) + wx*(t-s))*scale;
    gradient[2*n+i] = (high-low)*scale;
}

extern "C" __global__ void fnirt_normal(
    const double *field, const float *w, const double *cross, const double *delta,
    double *out, int n, int count, int scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double x = field[i], y = field[n+i], z = field[2*n+i];
    double r0 = w[i]*x + w[n+i]*y + w[2*n+i]*z;
    double r1 = w[n+i]*x + w[3*n+i]*y + w[4*n+i]*z;
    double r2 = w[2*n+i]*x + w[4*n+i]*y + w[5*n+i]*z;
    if (scale) {
        r0 += cross[i] * *delta;
        r1 += cross[n+i] * *delta;
        r2 += cross[2*n+i] * *delta;
    }
    out[i] = r0/count;
    out[n+i] = r1/count;
    out[2*n+i] = r2/count;
}
"""


def sample(volume, coordinates, derivatives, retain_extrapolated=False):
    import torch
    from ._cuda import launch

    points = coordinates.contiguous()
    values = volume.new_empty(points.shape[1:])
    valid = torch.empty_like(values, dtype=torch.bool)
    gradient = torch.empty_like(points) if derivatives else None
    n = values.numel()
    with torch.cuda.device(volume.device):
        launch("fnirt_sample", (n + 255) // 256, 256, volume, points, values, valid,
               gradient if derivatives else values, n, *volume.shape, *volume.stride(),
               int(derivatives), int(retain_extrapolated))
    # Extrapolation is an output-value option only. As in the CPU
    # sampler, exclude unsupported points from derivatives used for fitting.
    if derivatives and retain_extrapolated:
        gradient.mul_(valid)
    return values, valid, gradient


def normal_product(field, weights, cross, delta, count):
    import torch
    from ._cuda import launch

    field = field.contiguous()
    result = torch.empty_like(field)
    n = field.numel() // 3
    with torch.cuda.device(field.device):
        launch("fnirt_normal", (n + 255) // 256, 256, field, weights.contiguous(),
               cross if cross is not None else field, delta if delta is not None else field,
               result, n, count, int(delta is not None))
    return result

def bending_normal(coefficients, grams, mixed):
    import ctypes
    from ._cuda import launch

    source = coefficients.contiguous()
    n = source.numel()
    shape, strides = source.shape[1:], source.stride()[1:]
    for axis, (size, stride) in enumerate(zip(shape, strides)):
        target = coefficients.new_empty(((3, 6, 1)[axis], n))
        launch("gram_axis", (n+255)//256, 256, source, target, grams[axis],
               size, stride, n, axis, ctypes.c_double(mixed))
        source = target
    return source.view_as(coefficients)
