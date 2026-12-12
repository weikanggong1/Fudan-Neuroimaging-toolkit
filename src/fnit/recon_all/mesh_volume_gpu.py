"""FNIT CUDA inference for the ScaleSurfer v8 volume checkpoint.

Independent implementation of the architecture and label mapping documented
by Voytek Lab (Copyright 2026 Voytek Lab, Apache-2.0), revision b102700ed6:
https://github.com/voytekresearch/scalesurfer/tree/b102700ed680c2b051e9627b10b33bab5a3a663d
External weights: https://huggingface.co/rphammonds/scalesurfer-v8
No training code, external runtime or model files are bundled here.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# Sorted FreeSurfer IDs, in the order of the checkpoint's classifier rows.
_LABELS = (
    0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28,
    30, 31, 41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 62,
    63, 72, 77, 80, 85, 251, 252, 253, 254, 255,
    *range(1000, 1036), *range(2000, 2036),
)


def _features(x, state, name):
    """Two convolution, group normalization and GELU passes."""
    for layer in (0, 4):
        prefix = f"{name}.net."
        x = F.conv3d(x, state[prefix + f"{layer}.weight"], padding=1)
        groups = math.gcd(8, x.shape[1])
        norm = prefix + str(layer + 1)
        x = F.gelu(F.group_norm(x, groups, state[norm + ".weight"], state[norm + ".bias"]))
    return x


def _attention(x, state):
    """Four-head pre-norm attention at the 8³ bottleneck."""
    device = x.device
    freq = torch.linspace(0, math.log(64), 16, device=device, dtype=x.dtype).exp() * math.pi
    phase = torch.linspace(-1, 1, 8, device=device, dtype=x.dtype)[:, None] * freq
    pos = torch.cat((phase.sin(), phase.cos()), -1)
    # The first coordinate is the slowest axis in the flattened RAS grid.
    ids = torch.arange(512, device=device)
    index = torch.stack((ids // 64, ids // 8 % 8, ids % 8), -1)
    tokens = x.flatten(2).transpose(1, 2) + pos[index].reshape(1, 512, 96)
    for layer in range(2):
        prefix = f"transformer.layers.{layer}."

        def pair(name):
            return state[prefix + name + "weight"], state[prefix + name + "bias"]

        norm = F.layer_norm(tokens, (96,), *pair("norm1."))
        qkv = F.linear(norm, *pair("self_attn.in_proj_"))
        q, k, v = qkv.reshape(1, 512, 3, 4, 24).permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(tokens)
        tokens = tokens + F.linear(attended, *pair("self_attn.out_proj."))
        norm = F.layer_norm(tokens, (96,), *pair("norm2."))
        tokens = tokens + F.linear(F.gelu(F.linear(norm, *pair("linear1."))), *pair("linear2."))
    return tokens.transpose(1, 2).reshape_as(x)


def _classify(features, state):
    # A full FP32 logit tensor would consume 7.375 GiB. Each block uses 118 MiB.
    vectors = features.movedim(1, -1).reshape(-1, 12)
    lut = torch.tensor(_LABELS, dtype=torch.int32, device=vectors.device)
    out = torch.empty(vectors.shape[0], device=vectors.device, dtype=torch.int32)
    chunk = 2 ** 18
    for start in range(0, len(out), chunk):
        region = slice(start, start + chunk)
        normalized = F.layer_norm(vectors[region], (12,), state["token_norm.weight"],
                                  state["token_norm.bias"])
        scores = F.linear(normalized, state["classifier.weight"], state["classifier.bias"])
        out[region] = lut[scores.argmax(-1)]
        del scores
    return out.reshape(features.shape[2:])


@torch.inference_mode()
def predict_volume(conformed: torch.Tensor, state: dict) -> torch.Tensor:
    """Segment one CUDA uint8 256³ LIA orig.mgz array into CUDA int32 aparc+aseg IDs.

    Pass the verified transunet3d.safetensors state dictionary from
    rphammonds/scalesurfer-v8 revision 5764b690df77604c76db0565eb371b1926cc81b6.
    The caller controls TF32. The calculation never enables half precision.
    """
    if not conformed.is_cuda or conformed.dtype != torch.uint8 or conformed.shape != (256,) * 3:
        raise ValueError("expected a CUDA uint8 256³ LIA tensor")
    if not all(t.dtype == torch.float32 for t in state.values()):
        raise ValueError("expected FP32 volume-model weights")
    with torch.autocast("cuda", enabled=False):
        weights = {
            k.removeprefix("_orig_mod."): t.to(
                device=conformed.device,
                memory_format=torch.channels_last_3d if t.ndim == 5 else torch.contiguous_format,
            ) for k, t in state.items()
        }
        if weights["classifier.weight"].shape != (len(_LABELS), 12):
            raise ValueError("expected the 118-class ScaleSurfer v8 checkpoint")
        # LIA -> RAS. Normalize the entire grid, including the background.
        ras = conformed.permute(0, 2, 1).flip((0, 2)).contiguous().float()
        std, mean = torch.std_mean(ras, correction=1)
        x = ((ras - mean) / std.clamp_min(1e-6))[None, None]
        x = _features(x, weights, "stem")
        skip = []
        for level in range(1, 6):
            skip.append(x)
            x = F.conv3d(x, weights[f"down{level}.down.weight"], stride=2, padding=1)
            x = _features(x, weights, f"down{level}.block")
        x = _attention(_features(x, weights, "bottleneck_conv"), weights)
        for level in range(5, 0, -1):
            x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
            x = F.conv3d(x, weights[f"up{level}.reduce.weight"])
            x = torch.cat((x, skip.pop()), dim=1)
            x = _features(x, weights, f"up{level}.block")
        labels = _classify(x, weights)
        return labels.flip((0, 2)).permute(0, 2, 1).contiguous()
