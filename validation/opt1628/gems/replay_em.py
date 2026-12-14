"""Time a fixed number of EM steps on the first real thalamic intensity grid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from fnit import FNIT_fs_segment_subregions
from fnit.gems import core
from fnit.gems.gaussian import (
    _class_posterior_from_log_prior, _fit_valid_gaussians, gaussian_log_likelihood,
    label_posterior, update_gaussians,
)


class Captured(Exception):
    """Stop this isolated benchmark before fitting the next deformation."""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(files, atlas):
    saved = {}
    original = core.initialise_gaussians

    def stop(image, priors, ids, **kwargs):
        params = original(image, priors, ids, **kwargs)
        saved.update(image=image.detach(), priors=priors.detach(), ids=ids.detach(),
                     params=params, kwargs=kwargs)
        raise Captured

    with patch.object(core, "initialise_gaussians", stop):
        try:
            FNIT_fs_segment_subregions(**files, atlas_root=atlas, device="cuda:0",
                                       structures="thalamus", threads=4)
        except Captured:
            return saved
    raise RuntimeError("Thalamus intensity EM not reached")


@torch.no_grad()
def replay(image, priors, ids, params, kwargs, cached, iterations):
    log_prior = core._em_log_prior(priors, image, params) if cached else None
    if cached and log_prior is None:
        raise ValueError("The fixed-prior path was not active")
    for i in range(iterations + 1):
        likelihood = gaussian_log_likelihood(image, params)
        if cached:
            post, cost = _class_posterior_from_log_prior(log_prior, likelihood)
        else:
            post, cost = label_posterior(priors, likelihood, ids)
        if i != iterations:
            if cached:
                params = _fit_valid_gaussians(image.reshape(-1, 1), post.reshape(len(ids), -1), **kwargs)
            else:
                params = update_gaussians(image, post, **kwargs)
    return post, cost, params.means, params.covariances


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("subject", "atlas", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists() or not args.atlas.is_dir():
        raise ValueError("Provide a new output file and a prepared atlas directory")
    inputs = {"t1": args.subject / "mri/norm.mgz",
              "coarse_segmentation": args.subject / "mri/aseg.mgz",
              "wmparc": args.subject / "mri/wmparc.mgz"}
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory))
    data = capture(inputs, args.atlas)
    image, ids = data["image"], data["ids"]
    if (image.ndim != 3 or image.shape[1:] != (1, 1) or not bool(torch.isfinite(image).all())
            or not bool((image != 0).all()) or not torch.equal(ids, torch.arange(len(ids), device=ids.device))):
        raise ValueError("Unexpected packed intensity grid")
    times = [[], []]
    n = 12
    for pair in range(7):
        results = {}
        for choice in ((0, 1) if pair % 2 == 0 else (1, 0)):
            torch.cuda.synchronize()
            start = perf_counter()
            results[choice] = replay(**data, cached=bool(choice), iterations=n)
            torch.cuda.synchronize()
            if pair:
                times[choice].append(perf_counter() - start)
        if not all(torch.equal(x, y) for x, y in zip(results[0], results[1])):
            raise RuntimeError("Posterior, unpenalized cost or Gaussian parameters differ")
        del results
    result = dict(contrast="thalamus, first intensity stage", device=props.name,
                  n_voxels=image.numel(), n_classes=len(ids), repetitions=6, iterations=n,
                  input_sha256={k: sha(f) for k, f in inputs.items()},
                  baseline_s=times[0], candidate_s=times[1],
                  baseline_median=median(times[0]), candidate_median=median(times[1]),
                  paired_ratio=median(x / y for x, y in zip(*times)),
                  max_reserved_bytes=torch.cuda.max_memory_reserved(), exactly_equal=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
