"""Pinned external checkpoints and geometry for the experimental T1 GPU path."""
from pathlib import Path
import hashlib
import os
import tempfile
import urllib.request

_HUB = "https://huggingface.co/rphammonds/scalesurfer-"
_ICO = ("https://raw.githubusercontent.com/voytekresearch/scalesurfer/"
        "b102700ed680c2b051e9627b10b33bab5a3a663d/scalesurfer/surface/templates/")
FILES = {
    "transunet3d.safetensors": (
        _HUB + "v8/resolve/5764b690df77604c76db0565eb371b1926cc81b6/",
        10493216, "13d135a87c5d912034c9f33eb2cda051068074cffe2e14b022f8fd1ff95aed69"),
    "meshnet.safetensors": (
        _HUB + "surface/resolve/9a7e38505d4621a88ac931beddb033e30ba173de/",
        18383544, "8ac1cdaeadc326b1396fc56c6d2d11bc8585aa668f5d2036364d6755120df791"),
    "fsaverage_ico.npz": (
        _ICO, 14282193, "66ab495bd74db96ea00a47fdbd832c3337d7d2d693d4a05361ee5c469d06240b"),
    "fsaverage_label_centroids.npz": (
        _ICO, 5188, "3849658fb00660b72a0a8b4a535d0909b258ed7bb6fc6a32e50d1243fe4a5158"),
}


def verify_assets(directory, *, download=False):
    """Offline by default. Only fetch missing files from the original authors."""
    directory = Path(directory)
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    for name, (prefix, size, digest) in FILES.items():
        dst = directory / name
        if download and not dst.exists():
            with urllib.request.urlopen(prefix + name, timeout=120) as response:
                data = response.read(size + 1)
            if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Upstream size or digest mismatch for {name}")
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
                tmp.write(data)
            os.replace(tmp.name, dst)
        if dst.stat().st_size != size or hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected asset: {name}")
    return {k: v[2] for k, v in FILES.items()}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true",
                        help="Fetch missing assets for non-commercial academic research")
    print(verify_assets(**vars(parser.parse_args())))
