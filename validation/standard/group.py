"""Single-subject dictionary fitting on sampled real BOLD time courses."""

import nibabel as nib
import numpy as np


def _samples(inputs):
    image = nib.load(inputs["bold"])
    mask = nib.load(inputs["bold_mask"])
    if (image.ndim != 4 or image.shape[:3] != mask.shape
            or not np.allclose(image.affine, mask.affine, atol=1e-5, rtol=0)):
        raise ValueError("Expected a 4D BOLD series and a matching foreground mask")
    indices = np.flatnonzero(np.asanyarray(mask.dataobj) > 0)
    if len(indices) < 512:
        raise ValueError("Dictionary learning requires 512 foreground voxels")
    selected = np.random.default_rng(0).choice(indices, 512, replace=False)
    samples = np.asanyarray(image.dataobj)[np.unravel_index(selected, mask.shape)]
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite BOLD sample")
    return np.ascontiguousarray(samples, dtype=np.float64)


def build(name, inputs, out, device):
    """Return two timed callables and one atom-by-time output pair."""
    import h5py
    from sklearn.decomposition import MiniBatchDictionaryLearning
    from fnit.dictionary_learning import FNIT_dictionary_learning, FNIT_dictionary_learning_streaming

    if name not in {"FNIT_dictionary_learning", "FNIT_dictionary_learning_streaming"}:
        raise ValueError(f"Unknown dictionary task {name}")
    streaming = name == "FNIT_dictionary_learning_streaming"
    if streaming and not str(device).startswith("cuda"):
        raise ValueError("FNIT_dictionary_learning_streaming requires CUDA")
    samples = _samples(inputs)
    projected = out / "bold_projected.h5"
    if streaming:
        with h5py.File(projected, "w") as handle:
            handle.create_dataset("data", data=samples)
    candidate, reference = out / "fnit.npy", out / "native.npy"
    parameters = dict(dicl_dim=8, max_iter=3, random_state=0)

    def native():
        if streaming:
            with h5py.File(projected, "r") as handle:
                values = handle["data"][:]
        else:
            values = samples
        std = values.std(axis=0)
        std[std == 0] = 0.1
        standardized = (values - values.mean(axis=0)) / std
        model = MiniBatchDictionaryLearning(
            n_components=parameters["dicl_dim"], max_iter=parameters["max_iter"],
            random_state=parameters["random_state"], batch_size=32, alpha=1.0,
            fit_algorithm="lars", transform_n_nonzero_coefs=1,
        )
        atoms = model.fit(standardized).components_
        atoms = atoms - atoms.mean(axis=1, keepdims=True)
        scale = np.sqrt(np.mean(atoms ** 2))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Degenerate reference dictionary")
        np.save(reference, atoms / scale, allow_pickle=False)

    def run():
        if streaming:
            result = FNIT_dictionary_learning_streaming(
                projected_dir=out, modality_names=["bold"], device=device,
                batch_size=32, sparse_iterations=1000, alpha=1.0, feature_block=4096,
                **parameters,
            )
        else:
            result = FNIT_dictionary_learning(projected={"bold": samples}, device=device, **parameters)
        np.save(candidate, result["bold"], allow_pickle=False)

    return native, run, [("dictionary", candidate, reference, "atoms")]
