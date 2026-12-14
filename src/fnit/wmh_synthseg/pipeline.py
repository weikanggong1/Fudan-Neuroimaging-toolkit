"""WMH-SynthSeg inference and output volumes.

Adapted from FreeSurfer 8.2.0-1 ``mri_WMHsynthseg/WMHSynthSeg/inference.py``.
See ``THIRD_PARTY_NOTICES.md`` and ``licenses/FreeSurfer.txt``.
"""

from dataclasses import dataclass
import csv
import os
from pathlib import Path

import numpy as np
import nibabel as nib
import torch

from .._dmri import configure_device
from ..synthseg_parc.precision import cuda_tf32_scope, validate_cudnn_tf32
from .._nib import FNITNifti1Image, load_image
from ..weights import resolve_weights
from .model import UNet3D
from .spatial import align_volume_to_ref, myzoom_torch


LABEL_IDS = (0, 14, 15, 16, 24, 77, 85, 2, 3, 4, 7, 8, 10, 11, 12, 13,
             17, 18, 26, 28, 41, 42, 43, 46, 47, 49, 50, 51, 52, 53,
             54, 58, 60)
LABEL_NAMES = ('background', '3rd-ventricle', '4th-ventricle', 'brainstem',
               'extracerebral_CSF', 'WMH', 'optic-chiasm', 'left-white-matter',
               'left-cortex', 'left-lateral-ventricle', 'left-cerebellum-white-matter',
               'left-cerebellum-cortex', 'left-thalamus', 'left-caudate',
               'left-putamen', 'left-pallidum', 'left-hippocampus', 'left-amygdala',
               'left-accumbens', 'left-ventral-DC', 'right-white-matter',
               'right-cortex', 'right-lateral-ventricle',
               'right-cerebellum-white-matter', 'right-cerebellum-cortex',
               'right-thalamus', 'right-caudate', 'right-putamen',
               'right-pallidum', 'right-hippocampus', 'right-amygdala',
               'right-accumbens', 'right-ventral-DC')


def _restore_mirror(logits, channels, shape):
    """Undo the padded left/right flip and reindex classes in one gather."""
    d, h, w = shape
    order = torch.as_tensor(channels, device=logits.device)
    depth = logits.shape[2] - 1 - torch.arange(d, device=logits.device)
    return logits[0, order[:, None], depth, :h, :w]


def _output_image(data, affine):
    """Match original MRIwrite's fresh float32 NIfTI header on the new grid.

    The output is RAS-aligned/upscaled and possibly cropped. Input scanner
    extensions and qform/sform codes do not describe that grid and must not
    be copied into the segmentation or lesion-probability image.
    """
    return FNITNifti1Image(np.asarray(data, dtype=np.float32), affine,
                          nib.Nifti1Header())


@dataclass
class WMHResult:
    segmentation: FNITNifti1Image
    lesion_probability: FNITNifti1Image | None
    volumes_mm3: dict[int, float]


def _write_volumes_csv(volumes_mm3, segmentation_path, csv_path):
    ordered = np.asarray([volumes_mm3[label] for label in LABEL_IDS], dtype=np.float32)
    with Path(csv_path).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Input-file', 'Intracranial-volume',
                         *(f'{name}({label})' for label, name in zip(LABEL_IDS, LABEL_NAMES)
                           if label != 0)])
        writer.writerow([str(segmentation_path), str(np.sum(ordered[1:])),
                         *(str(value) for value in ordered[1:])])


class WMHSynthSeg:
    def __init__(self, weights=None, device='cpu', threads=None, *,
                 full_view_blocks=True, cudnn_tf32=True):
        validate_cudnn_tf32(cudnn_tf32)
        self.cudnn_tf32 = cudnn_tf32
        self.device = configure_device(device, configure_precision=False)
        if threads is not None:
            torch.set_num_threads(os.cpu_count() if threads < 0 else threads)
        checkpoint_path = resolve_weights('WMH-SynthSeg_v10_231110.pth', explicit=weights)
        # The checkpoint also contains NumPy scalars and optimizer state.
        # Map regular zip checkpoints lazily. Only the network weights need
        # to reach the GPU. Older non-zip checkpoints still load normally.
        cuda = self.device.type == 'cuda'
        if cuda:
            with torch.device('meta'):
                self.model = UNet3D()
            with Path(checkpoint_path).open('rb') as stream:
                mapped = stream.read(4) == b'PK\x03\x04'
        else:
            self.model = UNet3D()
            mapped = False
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False, mmap=mapped)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True, assign=cuda)
        del checkpoint
        self.model.to(self.device, dtype=torch.float32 if cuda else None)
        self.model.eval()
        self.full_view_blocks = full_view_blocks
        self.labels = torch.tensor(LABEL_IDS, device=self.device)

    def _release_cuda_cache(self):
        """Release unreferenced stage buffers on the explicitly chosen device."""
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    @torch.no_grad()
    def __call__(self, image, crop=False, save_lesion_probabilities=False):
        # The larger CUDA full-view convolution needs its original workspace
        # to reproduce the existing result. Crop inference uses the verified
        # bounded schedule; restore the dispatch mode even when inference fails.
        previous = self.model._memory_efficient_inference
        previous_blocks = getattr(self.model, '_block_full_view', False)
        blocks = self.device.type == 'cuda' and not crop and getattr(self, 'full_view_blocks', False)
        self.model._block_full_view = blocks
        self.model._memory_efficient_inference = self.device.type != 'cuda' or crop or blocks
        try:
            with cuda_tf32_scope(self.device, getattr(self, 'cudnn_tf32', True)):
                return self._predict(image, crop, save_lesion_probabilities)
        finally:
            self.model._memory_efficient_inference = previous
            self.model._block_full_view = previous_blocks

    def _predict(self, image, crop, save_lesion_probabilities):
        volume = load_image(image)
        data, affine = volume.get_fdata(), volume.affine
        data = np.squeeze(data)
        if data.ndim != 3:
            raise ValueError('WMH-SynthSeg accepts a single 3D volume')
        image_torch = torch.tensor(data.astype(float), device=self.device)
        image_torch, aff2 = align_volume_to_ref(image_torch, affine,
                                                aff_ref=np.eye(4), return_aff=True,
                                                n_dims=3)
        image_torch = image_torch / torch.max(image_torch)
        voxsize = np.sqrt(np.sum(aff2 ** 2, axis=0))[:-1]
        upscaled = myzoom_torch(image_torch, voxsize, device=self.device)
        aff_upscaled = aff2.copy()
        for axis in range(3):
            aff_upscaled[:-1, axis] = aff_upscaled[:-1, axis] / voxsize[axis]
        aff_upscaled[:-1, -1] -= aff_upscaled[:-1, :-1] @ (0.5 * (voxsize - 1))
        if crop:
            upscaled, aff_upscaled = self._crop(upscaled, aff_upscaled)
            # Preliminary crop inference creates large cached blocks which
            # subsequent softmax/crop temporaries can fragment. All of those
            # local tensors are gone when _crop returns.
            self._release_cuda_cache()
        shape = upscaled.shape
        padded_shape = tuple((np.ceil(np.array(shape) / 32) * 32).astype(int))
        padded = torch.zeros(padded_shape, device=self.device, dtype=next(self.model.parameters()).dtype)
        padded[:shape[0], :shape[1], :shape[2]] = upscaled
        legacy_cuda = self.device.type == 'cuda' and not self.model._memory_efficient_inference
        probabilities = None
        if self.device.type == 'cuda' and not legacy_cuda:
            # Allocate the retained probability buffer before the large CNN
            # blocks exist. Otherwise a small probability tensor can split
            # a multi-GB cached GroupNorm block and prevent its release.
            probabilities = torch.empty((33, *shape), dtype=padded.dtype, device=self.device)
        pred1 = self.model(padded[None, None])[0, :33, :shape[0], :shape[1], :shape[2]]
        flip_channels = list(range(7)) + list(range(20, 33)) + list(range(7, 20))
        if legacy_cuda:
            pred2 = torch.flip(self.model(torch.flip(padded, [0])[None, None]), [2])
            pred2 = pred2[0, :33, :shape[0], :shape[1], :shape[2]]
            probabilities = 0.5 * torch.softmax(pred1, dim=0)
            probabilities += 0.5 * torch.softmax(pred2[flip_channels], dim=0)
        else:
            if probabilities is None:
                probabilities = 0.5 * torch.softmax(pred1, dim=0)
            else:
                torch.softmax(pred1, dim=0, out=probabilities)
                probabilities.mul_(0.5)
            del pred1
            self._release_cuda_cache()
            flipped = self.model(torch.flip(padded, [0])[None, None])
            pred2 = _restore_mirror(flipped, flip_channels, shape)
            del flipped
            probabilities += 0.5 * torch.softmax(pred2, dim=0)
            del pred2
        segmentation = self.labels[torch.argmax(probabilities, dim=0)].cpu().numpy()
        volumes = probabilities.sum(dim=(1, 2, 3)).cpu().numpy()
        # FreeSurfer MRIwrite uses a default NIfTI header, yielding float32 labels.
        seg_volume = _output_image(segmentation, aff_upscaled)
        lesion_volume = None
        if save_lesion_probabilities:
            lesion = probabilities[LABEL_IDS.index(77)].cpu().numpy()
            lesion_volume = _output_image(lesion, aff_upscaled)
        return WMHResult(seg_volume, lesion_volume,
                         {label: float(value) for label, value in zip(LABEL_IDS, volumes)})

    def _crop(self, upscaled, affine):
        target = (192, 224, 192)
        cuboid = torch.zeros(target, device=self.device, dtype=next(self.model.parameters()).dtype)
        input_starts = [max(0, int(np.floor((s - t) / 2))) for s, t in zip(upscaled.shape, target)]
        output_starts = [max(0, int(np.floor((t - s) / 2))) for s, t in zip(upscaled.shape, target)]
        length = [min(s, t) for s, t in zip(upscaled.shape, target)]
        ins = tuple(slice(start, start + n) for start, n in zip(input_starts, length))
        outs = tuple(slice(start, start + n) for start, n in zip(output_starts, length))
        cuboid[outs] = upscaled[ins]
        prelim = self.model(cuboid[None, None])[0, :33]
        p = torch.softmax(prelim, dim=0)
        ventricle = sum(p[LABEL_IDS.index(label)] for label in (10, 49, 4, 43))
        grid = torch.meshgrid(*(torch.arange(size, device=self.device) for size in target),
                              indexing='ij')
        den = ventricle.sum()
        starts = [max(0, int((ventricle * axis).sum() / den + initial - size / 2))
                  for axis, initial, size in zip(grid, input_starts, target)]
        upscaled = upscaled[tuple(slice(start, None) for start in starts)]
        affine = affine.copy()
        affine[:3, 3] += affine[:3, :3] @ np.asarray(starts)
        upscaled = upscaled[tuple(slice(0, size) for size in target)]
        return upscaled, affine
