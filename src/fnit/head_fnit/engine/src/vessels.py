"""Native PyTorch inference for VesselBoost manual_0429 and 3D component cleanup.

Checkpoint layout and tiling follow VesselBoost v2.0.5 (K. Marshall Xu et al.).
No model code, network downloads or unpickled objects from a remote repository.
"""
import hashlib
import io
import itertools
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

WEIGHT_SHA256 = "fb318efe161b0036f2af2585fb282dd92ab45c6f0258422154340f05a2b3ef80"
WEIGHT_BYTES = 26397082
WEIGHT_FILE = Path("mra/VesselBoost/manual_0429")
WEIGHT_URL = ("https://huggingface.co/BrainVascuLab/VesselBoost/resolve/"
              "f5cdbee052dde4f2a2a270674fd1c8d64dc8e861/weights/manual_0429")


def checkpoint(assets):
    """Verify the exact bytes passed to torch.load, including symlink targets."""
    path = Path(assets) / WEIGHT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See docs/head_fnit/MRA.md")
    if path.stat().st_size != WEIGHT_BYTES:
        raise ValueError("TOF checkpoint size mismatch")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != WEIGHT_SHA256:
        raise ValueError("TOF checkpoint digest mismatch")
    return payload


def _inference(patches, params):
    def conv(x, layer, op=F.conv3d, **options):
        return op(x, params[layer+".weight"], params[layer+".bias"], **options)

    def block(x, prefix):
        for stage in (0, 3):
            x = conv(x, prefix+str(stage), padding=1)
            bn = prefix+str(stage+1)
            x = F.batch_norm(x, params[bn+".running_mean"], params[bn+".running_var"],
                             params[bn+".weight"], params[bn+".bias"], training=False)
            x = F.relu(x, inplace=True)
        return x

    features = []
    x = patches.contiguous(memory_format=torch.channels_last_3d)
    for depth in range(1, 5):
        features.append(block(x, f"EncB{depth}.convb.convb."))
        x = F.max_pool3d(features[-1], 2)
    x = block(x, "bridge.convb.")
    for depth in range(1, 5):
        x = conv(x, f"DecB{depth}.upsample", F.conv_transpose3d, stride=2)
        x = block(torch.cat([features.pop(), x], 1), f"DecB{depth}.convb.convb.")
    return conv(x, "out").sigmoid()


def _nearest_endpoints(x, shape):
    # scipy.ndimage.zoom(order=0, grid_mode=False) samples voxel centres
    # with both endpoints fixed. torch.interpolate(nearest) uses another grid.
    for axis, (a, b) in enumerate(zip(x.shape, shape)):
        if a != b:
            pos = torch.arange(b, device=x.device, dtype=torch.float64)
            indices = (pos * ((a-1) / max(1, b-1)) + .5).floor().long()
            x = x.index_select(axis, indices)
    return x


@torch.inference_mode()
def predict(raw, assets, device="cuda:0"):
    """Standardise the complete resized acquisition before extracting disjoint cubes."""
    if raw.ndim != 3 or min(raw.shape) < 8:
        raise ValueError("Expected a nonempty 3D TOF magnitude volume")
    weights = torch.load(io.BytesIO(checkpoint(assets)), map_location="cpu", weights_only=True)
    params = {}
    for name, value in weights.items():
        params[name] = value.to(device)
        if value.ndim == 5:
            params[name] = params[name].contiguous(memory_format=torch.channels_last_3d)
    padded = tuple(64 * math.ceil(n / 64) for n in raw.shape)
    data = torch.as_tensor(np.ascontiguousarray(raw, dtype=np.float32), device=device)
    data = _nearest_endpoints(data, padded).double()
    sd, mean = torch.std_mean(data, correction=0)
    if not torch.isfinite(sd) or sd <= 0:
        raise ValueError("Non-finite or flat TOF input")
    data = data.sub_(mean).div_(sd).float()
    output = torch.empty_like(data)
    tiles = [tuple(slice(i, i+64) for i in start)
             for start in itertools.product(*(range(0, n, 64) for n in padded))]
    for pos in range(0, len(tiles), 2):
        pair = tiles[pos:pos+2]
        patches = torch.stack([data[sl] for sl in pair], 0).unsqueeze(1)
        batch = _inference(patches, params)
        for i, sl in enumerate(pair):
            output[sl] = batch[i, 0]
    result = _nearest_endpoints(output, raw.shape)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite TOF response")
    return result


def _connected(binary, minimum=10):
    """26-neighbour components on a padded sparse graph including all border voxels."""
    padded = F.pad(binary, (1,)*6, value=False).contiguous()
    index = padded.view(-1).nonzero(as_tuple=True)[0]
    if not index.numel():
        raise ValueError("No positive TOF candidates")
    ids = torch.arange(len(index), device=index.device)
    lookup = torch.full((padded.numel(),), -1, dtype=torch.int32, device=index.device)
    lookup[index] = ids.int()
    edges = []
    for delta in itertools.product((-1, 0, 1), repeat=3):
        step = sum(i*j for i, j in zip(delta, padded.stride()))
        if step > 0:
            neighbour = lookup[index + step]
            present = neighbour >= 0
            edges.append((ids[present], neighbour[present].long()))
    left, right = (torch.cat(parts) for parts in zip(*edges))
    root = ids
    while True:
        a, b = root[left], root[right]
        parent = root.clone()
        parent.scatter_reduce_(0, torch.maximum(a,b), torch.minimum(a,b), reduce="amin")
        parent = parent[parent]
        if torch.equal(root, parent):
            break
        root = parent
    counts = torch.bincount(root, minlength=len(index))
    retained = counts >= minimum
    kept = counts[retained]
    if not len(kept):
        raise ValueError("All vessel components below minimum size")
    padded.view(-1)[index] = retained[root]
    return padded[1:-1,1:-1,1:-1], len(kept), int(kept.max())


def _median(x):
    n = len(x)
    if not n:
        raise ValueError("No voxels for TOF statistics")
    # Use radix sort even for highly repeated scanner intensities. Averaging
    # the central pair also handles even sample counts without interpolation.
    ordered = x.sort().values
    return float(ordered[(n-1)//2:n//2+1].double().mean())


@torch.inference_mode()
def segment_tof(raw, brain, affine, assets, device="cuda:0", timings=None):
    """Return masked sigmoid response, native uint8 candidates and physical measurements."""
    if raw.shape != brain.shape:
        raise ValueError("TOF support grid mismatch")
    valid = torch.as_tensor(np.ascontiguousarray(brain, dtype=bool), device=device)
    def stamp(name, start):
        if timings is not None:
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            timings[name] = time.monotonic()-start
        return time.monotonic()
    started = time.monotonic()
    response = predict(raw, assets, device).masked_fill_(~valid, 0)
    started = stamp("model_s", started)
    mask, n, biggest = _connected(response >= .1)
    started = stamp("components_s", started)
    support, total = int(valid.sum()), int(mask.sum())
    if not .00001 < total / support < .25:
        raise ValueError("Check TOF support and vessel fraction")
    raw_t = torch.as_tensor(np.ascontiguousarray(raw, dtype=np.float32), device=device)
    positive = int((valid & (raw_t > 0)).sum())
    vessel_signal = _median(raw_t[mask])
    tissue_signal = _median(raw_t[valid])
    if not positive or vessel_signal <= tissue_signal:
        raise ValueError("Insufficient TOF vessel contrast")
    size = abs(float(np.linalg.det(affine[:3,:3])))
    measures = dict(components=n, retained_components=n, largest_component_fraction=biggest/total,
                    voxel_mm3=size, covered_voxels=support, covered_ml=support*size/1000,
                    vessel_voxels=total, vessel_mm3=total*size, vessel_ml=total*size/1000,
                    vessel_fraction=total/support, brain_positive_voxels=positive,
                    fraction_of_positive_brain=total/positive,
                    intensity_median_vessel=vessel_signal, intensity_median_inside=tissue_signal,
                    above_threshold_voxels_before_cleanup={str(t):int((response >= t).sum())
                                                          for t in (.1,.25,.5)})
    stamp("statistics_s", started)
    return response.cpu().numpy(), mask.byte().cpu().numpy(), measures

