"""Offline, float32 implementation of VesselBoost manual_0429. Research use.

Architecture and tiling follow KMarshallX/VesselBoost v2.0.5. See
VesselBoost.LICENSE and CONFIGURATION.md. No remote code or pickle globals are loaded.
"""
import hashlib
import itertools
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn

MODEL_SHA = 'fb318efe161b0036f2af2585fb282dd92ab45c6f0258422154340f05a2b3ef80'
MODEL_URL = ('https://huggingface.co/BrainVascuLab/VesselBoost/resolve/'
             'f5cdbee052dde4f2a2a270674fd1c8d64dc8e861/weights/manual_0429')


def verify_weights(tools):
    p = Path(tools) / 'mra/VesselBoost/manual_0429'
    if not p.is_file() or p.stat().st_size != 26397082 or hashlib.sha256(p.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError(f'Install the verified TOF checkpoint at {p}. See CONFIGURATION.md.')
    return p


class Stage(nn.Module):
    def __init__(self, src, dst, *, up=False, bridge=False):
        super().__init__()
        if up:
            self.upsample = nn.ConvTranspose3d(src, src, 2, stride=2)
            src += dst
        layers = []
        for width in (src, dst):
            layers += [nn.Conv3d(width, dst, 3, padding=1), nn.BatchNorm3d(dst), nn.ReLU()]
        self.convb = nn.Sequential(*layers) if bridge else nn.Sequential()
        if not bridge:
            self.convb.add_module('convb', nn.Sequential(*layers))

    def forward(self, data, skip=None):
        if skip is not None:
            data = torch.cat((skip, self.upsample(data)), dim=1)
        return self.convb(data)


class TOFModel(nn.Module):
    def __init__(self):
        super().__init__()
        for n, (a, b) in enumerate(zip((1, 16, 32, 64), (16, 32, 64, 128)), 1):
            self.add_module('EncB' + str(n), Stage(a, b))
            self.add_module('DecB' + str(n), Stage(512 // 2**n, 256 // 2**n, up=True))
        self.bridge = Stage(128, 256, bridge=True)
        self.out = nn.Conv3d(16, 1, 1)

    def forward(self, data):
        skip = []
        for n in range(1, 5):
            skip.append(getattr(self, 'EncB' + str(n))(data))
            data = nn.functional.max_pool3d(skip[-1], 2)
        data = self.bridge(data)
        for n in range(1, 5):
            data = getattr(self, 'DecB' + str(n))(data, skip.pop())
        return self.out(data)


def predict(volume, tools, threads=8, device='cpu'):
    """Return the pre-threshold sigmoid response at the original dimensions."""
    path = verify_weights(tools)
    if not 1 <= threads <= 8:
        raise ValueError('threads must be in [1,8]')
    if device != 'cpu' and not device.startswith('cuda'):
        raise ValueError('device must be cpu or cuda')
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    net = TOFModel()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    net.eval().to(device=device, memory_format=torch.channels_last_3d)
    dims = np.array(volume.shape)
    target = ((dims + 63) // 64) * 64
    data = ndi.zoom(np.asarray(volume, np.float64), target/dims, order=0, mode='nearest')
    scale = data.std()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('No input contrast')
    data -= data.mean()
    data /= scale
    data = data.astype(np.float32)
    out = np.empty_like(data)
    coords = [tuple(slice(i, i+64) for i in xyz) for xyz in
              itertools.product(*(range(0, d, 64) for d in target))]
    with torch.inference_mode():
        for i in range(0, len(coords), 2):
            tiles = coords[i:i+2]
            x = torch.as_tensor(np.stack([data[k] for k in tiles])[:, None], device=device)
            y = net(x.contiguous(memory_format=torch.channels_last_3d)).sigmoid().cpu().numpy()
            for key, patch in zip(tiles, y):
                out[key] = patch[0]
            if (i + 2) % 50 == 0 or i + 2 >= len(coords):
                print('TOF inference', min(i+2,len(coords)), '/', len(coords), flush=True)
    scores = ndi.zoom(out, dims/target, order=0, mode='nearest')
    if scores.shape != volume.shape or not np.isfinite(scores).all():
        raise ValueError('Invalid vessel prediction')
    return scores
