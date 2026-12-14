"""One fresh FNIT process, one T1, no access to the scoring directory."""
from pathlib import Path
import argparse
import json
from time import perf_counter

import nibabel as nib
import torch

from fnit import FNIT_WMHSynthSeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    gpu = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 20_000_000_000 / gpu.total_memory))
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()

    def stamp():
        torch.cuda.synchronize()
        return perf_counter()

    start = stamp()
    model = FNIT_WMHSynthSeg(weights=args.weights, device="cuda:0", threads=4,
                             full_view_blocks=True, cudnn_tf32=False)
    loaded = stamp()
    result = model(args.input, crop=False)
    predicted = stamp()
    nib.save(result.segmentation, args.output / "fnit.nii.gz")
    saved = stamp()
    steps = dict(init=loaded-start, infer=predicted-loaded, save=saved-predicted)
    params = next(model.model.parameters())
    if not params.is_cuda or params.dtype != torch.float32 or model.cudnn_tf32 is not False:
        raise RuntimeError("Expected FP32 CUDA convolution")
    report = dict(fnit_s=saved-start, steps=steps, allocated=torch.cuda.max_memory_allocated(),
                  reserved=torch.cuda.max_memory_reserved(), gpu=gpu.name,
                  gpu_uuid=str(getattr(gpu, 'uuid', '')), torch=torch.__version__,
                  tf32=model.cudnn_tf32, crop=False, volumes=result.volumes_mm3)
    (args.output/"measurement.json").write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
