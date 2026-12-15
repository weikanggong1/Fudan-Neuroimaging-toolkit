"""Array-based dictionary learning on CPU or CUDA."""

from __future__ import annotations

from typing import Mapping

import numpy as np


def fit_dicl(projected: Mapping[str, np.ndarray], dicl_dim: int,
             max_iter: int = 1000, random_state: int = 0, *,
             device: str = "cpu") -> dict[str, np.ndarray]:
    """Fit array inputs. CPU uses sklearn; CUDA runs the shared PyTorch solver."""
    if not projected or dicl_dim < 2 or max_iter < 1:
        raise ValueError("DicL requires modalities, dicl_dim >= 2 and max_iter >= 1")
    import torch
    target = torch.device(device)
    if target.type == "cuda":
        from .torch_backend import fit_dicl_gpu_arrays
        return fit_dicl_gpu_arrays(projected, dicl_dim, device, max_iter, random_state)
    if target.type != "cpu":
        raise ValueError("device must be cpu or cuda:N")
    from sklearn.decomposition import MiniBatchDictionaryLearning

    result = {}
    for name, data in projected.items():
        if data.shape[0] < dicl_dim:
            raise ValueError(f"Mask has fewer voxels than dicl_dim: {name}")
        mean = data.mean(axis=0)
        std = data.std(axis=0)
        std[std == 0] = 0.1
        samples = (data - mean) / std
        learner = MiniBatchDictionaryLearning(
            n_components=dicl_dim, max_iter=max_iter, batch_size=32,
            transform_n_nonzero_coefs=max(1, int(dicl_dim * 0.15)),
            random_state=random_state,
        )
        dictionary = learner.fit(samples).components_.T
        dictionary -= dictionary.mean(axis=0, keepdims=True)
        scale = np.sqrt(np.mean(dictionary ** 2))
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(f"Degenerate dictionary: {name}")
        result[name] = (dictionary / scale).T
    return result
