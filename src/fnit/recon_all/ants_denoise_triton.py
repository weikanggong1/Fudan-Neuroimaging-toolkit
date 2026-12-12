"""FNIT 单幅 T1 的 GPU 自适应非局部均值，固定脑图配方。

复用 FNIT ants_denoise_core.py 的权重和边界约定。顺序为 z、y、x，
x 最快。候选残差能量只与候选有关，先逐体素计算一次；每个中心
输出 27 个估计，最后按原顺序读取相邻中心，无原子加。CPU 只负责
调用和文件读写。要求已有 CUDA、PyTorch 和 Triton，不执行原软件。
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _padded_index(i, X: tl.constexpr, Y: tl.constexpr,
                  ROW: tl.constexpr, PLANE: tl.constexpr):
    return i % X + 3 + (i // X % Y + 3) * ROW + (i // (X * Y) + 3) * PLANE


@triton.jit
def _offset(k, R: tl.constexpr, ROW: tl.constexpr, PLANE: tl.constexpr):
    # R=1 表示 3³ 估计窗，R=2 表示 5³ 搜索窗。
    return ((k % (2*R+1) - R) + (k // (2*R+1) % (2*R+1) - R) * ROW
            + (k // ((2*R+1)*(2*R+1)) - R) * PLANE)


@triton.jit
def _statistics(I, M, V, RES, VALID, N, X: tl.constexpr, Y: tl.constexpr,
                Z: tl.constexpr, ROW: tl.constexpr, PLANE: tl.constexpr,
                B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    c = _padded_index(i, X, Y, ROW, PLANE)
    x, y, z = i % X, i // X % Y, i // (X * Y)
    total = tl.full((B,), 0.0, tl.float32)
    squares = tl.full((B,), 0.0, tl.float32)
    # 局部统计在影像边缘重复最外层体素，与其他窗口的截断处理不同。
    for k in tl.static_range(27):
        qx = tl.maximum(0, tl.minimum(X-1, x + k % 3 - 1))
        qy = tl.maximum(0, tl.minimum(Y-1, y + k // 3 % 3 - 1))
        qz = tl.maximum(0, tl.minimum(Z-1, z + k // 9 - 1))
        p = (qx + 3) + (qy + 3) * ROW + (qz + 3) * PLANE
        v = tl.load(I + p, i < N, 0).to(tl.float32)
        total += v
        squares += v * v
    mean = (total.to(tl.float64) / 27.0).to(tl.float32)
    var = ((squares.to(tl.float64) - (total * total).to(tl.float64) / 27.0) / 26.0).to(tl.float32)
    orig = tl.load(I + c, i < N, 0).to(tl.float32)
    tl.store(M + c, mean, i < N)
    tl.store(V + c, var, i < N)
    tl.store(RES + c, orig - mean, i < N)
    tl.store(VALID + c, tl.full((B,), 1, tl.int32), i < N)


@triton.jit
def _residual_energy(RES, VALID, ACTIVE, E, N,
                     ROW: tl.constexpr, PLANE: tl.constexpr, B: tl.constexpr):
    a = tl.program_id(0) * B + tl.arange(0, B)
    c = tl.load(ACTIVE + a, a < N, 0)
    d = tl.full((B,), 0.0, tl.float32)
    n = tl.full((B,), 0.0, tl.float32)
    for k in tl.static_range(27):
        p = c + _offset(k, 1, ROW, PLANE)
        v = tl.load(RES + p, a < N, 0.0)
        d += v * v
        n += tl.load(VALID + p, a < N, 0).to(tl.float32)
    tl.store(E + c, tl.div_rn(d, n), a < N)


@triton.jit
def _similar(M, V, I, p, mask, mc, vc, maximum):
    mq = tl.load(M + p, mask, 0.0)
    vq = tl.load(V + p, mask, 0.0)
    valid = (tl.load(I + p, mask, 0) > 0) & (mq > 1.e-5) & (vq > 1.e-5)
    mr = tl.div_rn(mc, mq)
    mi = tl.div_rn(maximum - mc, maximum - mq)
    vr = tl.div_rn(vc, vq)
    # 上界为 float32(1 / float32(0.95))，分母为零时两项比较不成立。
    ok = ((mr > 0.95) & (mr < 1.0526316165924072)) | ((mi > 0.95) & (mi < 1.0526316165924072))
    return valid & ok & (vr > 0.5) & (vr < 2.0)


@triton.jit
def _minimum(I, M, V, E, ACTIVE, MAXIMUM, SCALE, N,
             ROW: tl.constexpr, PLANE: tl.constexpr, B: tl.constexpr):
    a = tl.program_id(0) * B + tl.arange(0, B)
    c = tl.load(ACTIVE + a, a < N, 0)
    maximum = tl.load(MAXIMUM).to(tl.float32)
    mc = tl.load(M + c, a < N, 0.0)
    vc = tl.load(V + c, a < N, 0.0)
    best = tl.full((B,), 3.4028234663852886e38, tl.float32)
    for k in range(124):
        q = c + _offset(k + (k >= 62).to(tl.int32), 2, ROW, PLANE)
        ok = _similar(M, V, I, q, a < N, mc, vc, maximum)
        e = tl.load(E + q, (a < N) & ok, 0.0)
        best = tl.where(ok, tl.minimum(best, e), best)
    tl.store(SCALE + a, tl.where(best == 0.0, 1.0, best), a < N)


@triton.jit
def _weights(I, M, V, RES, VALID, ACTIVE, MAXIMUM, SCALE, W, N,
             ROW: tl.constexpr, PLANE: tl.constexpr, B: tl.constexpr):
    a = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.program_id(1)
    c = tl.load(ACTIVE + a, a < N, 0)
    maximum = tl.load(MAXIMUM).to(tl.float32)
    mc = tl.load(M + c, a < N, 0.0)
    vc = tl.load(V + c, a < N, 0.0)
    q = c + _offset(k + (k >= 62).to(tl.int32), 2, ROW, PLANE)
    ok = (a < N) & _similar(M, V, I, q, a < N, mc, vc, maximum)
    d = tl.full((B,), 0.0, tl.float32)
    n = tl.full((B,), 0.0, tl.float32)
    for j in tl.static_range(27):
        dp = _offset(j, 1, ROW, PLANE)
        overlap = ((tl.load(VALID + c + dp, ok, 0) != 0) &
                   (tl.load(VALID + q + dp, ok, 0) != 0))
        diff = tl.load(RES + q + dp, overlap, 0.0) - tl.load(RES + c + dp, overlap, 0.0)
        d += diff * diff
        n += overlap.to(tl.float32)
    d = tl.div_rn(d, tl.maximum(n, 1.0))
    scale = tl.load(SCALE + a, a < N, 1.0)
    exponent = tl.div_rn(-d, scale)
    weight = libdevice.exp(exponent.to(tl.float64)).to(tl.float32)
    tl.store(W + k * N + a, tl.where(ok & (d <= 3.0 * scale), weight, 0.0), a < N)


@triton.jit
def _normalizer(W, PEAK, DENOM, N, B: tl.constexpr):
    a = tl.program_id(0) * B + tl.arange(0, B)
    total = tl.full((B,), 0.0, tl.float32)
    peak = tl.full((B,), 0.0, tl.float32)
    for k in range(124):
        wk = tl.load(W + k * N + a, a < N, 0.0)
        total += wk
        peak = tl.maximum(peak, wk)
    peak = tl.where(peak == 0.0, 1.0, peak)
    tl.store(PEAK + a, peak, a < N)
    tl.store(DENOM + a, total + peak, a < N)


@triton.jit
def _estimate(I, ACTIVE, W, PEAK, DENOM, EST, N, NPAD,
              ROW: tl.constexpr, PLANE: tl.constexpr, B: tl.constexpr):
    a = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.program_id(1)
    c = tl.load(ACTIVE + a, a < N, 0)
    p = c + _offset(j, 1, ROW, PLANE)
    total = tl.full((B,), 0.0, tl.float32)
    for k in range(124):
        wk = tl.load(W + k * N + a, a < N, 0.0)
        q = p + _offset(k + (k >= 62).to(tl.int32), 2, ROW, PLANE)
        total += wk * tl.load(I + q, a < N, 0).to(tl.float32)
    peak = tl.load(PEAK + a, a < N, 1.0)
    denom = tl.load(DENOM + a, a < N, 1.0)
    total += peak * tl.load(I + p, a < N, 0).to(tl.float32)
    tl.store(EST + j * NPAD + c, tl.div_rn(total, denom), a < N)


@triton.jit
def _gather(I, VALID, MASK, EST, OUT, N, NPAD, X: tl.constexpr, Y: tl.constexpr,
            ROW: tl.constexpr, PLANE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    c = _padded_index(i, X, Y, ROW, PLANE)
    value = tl.load(I + c, i < N, 0).to(tl.float32)
    total = tl.full((B,), 0.0, tl.float32)
    count = tl.full((B,), 0.0, tl.float32)
    for j in range(27):
        q = c + _offset(j, 1, ROW, PLANE)
        good = tl.load(VALID + q, i < N, 0) != 0
        active = tl.load(MASK + q, i < N, 0) != 0
        estimate = tl.load(EST + (26-j) * NPAD + q, active, 0.0)
        total += tl.where(good, tl.where(active, estimate, value), 0.0)
        count += good.to(tl.float32)
    tl.store(OUT + i, tl.div_rn(total, count), i < N)


@torch.no_grad()
def denoise_tensor(image: torch.Tensor) -> torch.Tensor:
    """输入坐标顺序为 (X,Y,Z) 的三维 CUDA uint8；返回同网格 CUDA float32。

    固定 3³ 估计窗、5³ 搜索窗；拒绝非 CUDA 或超出固定重建尺寸的输入。
    逐批分配候选权重。精度策略保持 PyTorch 全局设置，不使用半精度。
    """
    if image.ndim != 3 or image.dtype != torch.uint8 or not image.is_cuda:
        raise ValueError("expected a 3D uint8 CUDA tensor")
    x, y, z = image.shape
    if min(x, y, z) < 1 or max(x, y, z) > 256:
        raise ValueError("the fixed recon-all profile requires each dimension in [1,256]")
    with torch.cuda.device(image.device):
        row, plane = x + 6, (x+6)*(y+6)
        raw = image.permute(2, 1, 0).contiguous()
        padded = torch.nn.functional.pad(raw, (3, 3, 3, 3, 3, 3)).reshape(-1)
        n, npad = image.numel(), padded.numel()
        f32 = dict(dtype=torch.float32, device=image.device)
        mean, var, res, energy = (torch.zeros(npad, **f32) for _ in range(4))
        valid = torch.zeros_like(padded)
        opts = dict(B=128, num_warps=4, enable_fp_fusion=False)
        grid = (triton.cdiv(n, 128),)
        _statistics[grid](padded, mean, var, res, valid, n, x, y, z, row, plane, **opts)
        mask = (padded > 0) & (mean > 1.e-5) & (var > 1.e-5)
        active = torch.nonzero(mask, as_tuple=False).reshape(-1).to(torch.int32)
        if not active.numel():
            return image.float()
        maximum = padded.max()
        _residual_energy[(triton.cdiv(active.numel(), 128),)](
            res, valid, active, energy, active.numel(), row, plane, **opts)
        estimate = torch.empty((27, npad), **f32)
        for private in active.split(2**21):
            size = private.numel()
            blocks = triton.cdiv(size, 128)
            scale, peak, denom = (torch.empty(size, **f32) for _ in range(3))
            weights = torch.empty((124, size), **f32)
            _minimum[(blocks,)](padded, mean, var, energy, private, maximum, scale,
                                size, row, plane, **opts)
            _weights[(blocks, 124)](padded, mean, var, res, valid, private, maximum,
                                    scale, weights, size, row, plane, **opts)
            _normalizer[(blocks,)](weights, peak, denom, size, **opts)
            _estimate[(blocks, 27)](padded, private, weights, peak, denom, estimate,
                                    size, npad, row, plane, **opts)
            del weights
        out = torch.empty_like(raw, dtype=torch.float32)
        _gather[grid](padded, valid, mask, estimate, out, n, npad, x, y, row, plane, **opts)
        return out.permute(2, 1, 0)
