"""Line-parallel periodic cubic prefilter used by the EDDY CUDA path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _filter_lines(source, forward, output, length, columns,
                  POLE: tl.constexpr, TAPS: tl.constexpr, BLOCK: tl.constexpr):
    # Parallelize across complete lines. Each lane follows the original FP64
    # initializations and recurrences in order, rounding to FP32 only at output.
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = col < columns
    z = tl.full((), POLE, tl.float64)
    value = tl.load(source + col, active, 0.).to(tl.float64)
    power = z
    for i in tl.static_range(1, TAPS):
        sample = tl.load(source + (length - i) * columns + col, active, 0.).to(tl.float64)
        value = value + power * sample
        power = power * z
    tl.store(forward + col, value, active)
    for i in range(1, length):
        offset = i * columns + col
        sample = tl.load(source + offset, active, 0.).to(tl.float64)
        value = sample + z * value
        tl.store(forward + offset, value, active)

    value = z * value
    power = z * z
    for i in tl.static_range(1, TAPS):
        sample = tl.load(forward + (i - 1) * columns + col, active, 0.)
        value = value + power * sample
        power = power * z
    value = value / (power - 1.)
    tl.store(output + (length - 1) * columns + col, value * 6., active)
    for j in range(1, length):
        offset = (length - 1 - j) * columns + col
        value = z * (value - tl.load(forward + offset, active, 0.))
        tl.store(output + offset, value * 6., active)


def prefilter_cuda(x, axis, pole, taps):
    """Apply one axis to a nonempty CUDA float32 tensor."""
    src = x.movedim(axis, 0).contiguous()
    length = src.shape[0]
    columns = src.numel() // length
    forward = torch.empty_like(src, dtype=torch.float64)
    result = torch.empty_like(src)
    with torch.cuda.device(x.device):
        _filter_lines[(triton.cdiv(columns, 64),)](
            src, forward, result, length, columns, pole, taps, 64,
            num_warps=2, enable_fp_fusion=False,
        )
    return result.movedim(0, axis).contiguous()
