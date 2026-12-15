"""Read subject manifests and verify paired inputs. No scientific software subprocesses."""

import argparse
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

FILES = (
    "dwi",
    "bvals",
    "bvecs",
    "brain_mask",
    "t1_brain",
    "t1_segmentation",
    "atlas_dwi",
)


def parse(reference=False):
    if not __debug__:
        raise RuntimeError(
            "Run without -O to keep all input and output assertions enabled"
        )
    parser = argparse.ArgumentParser(
        description="Paired multishell connectome validation"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases", type=int, nargs="+", help="One-based manifest row numbers"
    )
    if reference:
        parser.add_argument("--reference-bin", type=Path, required=True)
        parser.add_argument(
            "--reference-python", type=Path, default=Path(sys.executable)
        )
        parser.add_argument("--lut", type=Path, required=True)
    else:
        parser.add_argument("task", choices=("pre", "post", "score", "independent"))
    args = parser.parse_args()
    args.manifest = args.manifest.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    data = read(args.manifest)
    if not isinstance(data, list) or not data:
        parser.error("Manifest must be a nonempty JSON array of input objects")
    args.rows = data
    args.cases = args.cases or list(range(1, len(data) + 1))
    if len(set(args.cases)) != len(args.cases) or any(
        i < 1 or i > len(data) for i in args.cases
    ):
        parser.error("Missing or duplicate manifest row")
    return args


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def case(i):
    return f"case{i:02d}"


def load(args, i):
    row = args.rows[i - 1]
    inp = {k: (args.manifest.parent / row[k]).resolve(strict=True) for k in FILES}
    transform = np.asarray(row["DWI_to_T1"], dtype=np.float64)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(
            transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1.0e-3
        )
    ):
        raise ValueError("DWI_to_T1 must be a rigid homogeneous transform in world mm")
    dwi, mask, brain, seg, atlas = [
        nib.load(inp[k])
        for k in ("dwi", "brain_mask", "t1_brain", "t1_segmentation", "atlas_dwi")
    ]
    if dwi.shape != (*mask.shape, 117) or not np.allclose(
        dwi.affine, mask.affine, atol=1.0e-4
    ):
        raise ValueError("A matched 117-frame DWI and mask are required")
    if brain.shape != seg.shape or not np.allclose(
        brain.affine, seg.affine, atol=1.0e-4
    ):
        raise ValueError("T1 brain and parcellation do not share their grid")
    if (
        np.loadtxt(inp["bvecs"]).shape != (3, 117)
        or np.loadtxt(inp["bvals"]).size != 117
    ):
        raise ValueError("Expected 3 by 117 rotated FSL bvecs and 117 bvals")
    if not np.array_equal(np.unique(np.asarray(atlas.dataobj)), np.arange(85)):
        raise ValueError("All 84 regions and background must be present")
    voxel_map = np.linalg.inv(brain.affine) @ transform @ dwi.affine
    aligned = (
        affine_transform(
            (np.asarray(brain.dataobj) != 0).astype("uint8"),
            voxel_map,
            output_shape=mask.shape,
            order=0,
        )
        > 0
    )
    selected = np.asarray(mask.dataobj) > 0
    overlap = (
        2 * np.count_nonzero(selected & aligned) / (selected.sum() + aligned.sum())
    )
    if not overlap > 0.65:
        raise ValueError("Insufficient T1/DWI mask overlap")
    binding = dict(
        case=i,
        host=socket.gethostname(),
        files={k: sha(v) for k, v in inp.items()},
        DWI_to_T1=transform.tolist(),
        overlap=float(overlap),
    )
    file = args.output / "bindings" / case(i) / "binding.json"
    file.parent.mkdir(exist_ok=True, parents=True)
    if file.exists():
        # Private receipts may also include preparation times and archive checksums.
        previous = read(file)
        if any(previous.get(key) != value for key, value in binding.items()):
            raise ValueError(
                "Host or input binding changed, choose a new output directory"
            )
    else:
        save(file, binding)
    return inp, binding
