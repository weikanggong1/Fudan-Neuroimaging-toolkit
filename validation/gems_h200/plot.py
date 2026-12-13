"""按逐人计分记录绘制四组结构的轴位切片。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import ListedColormap

from .score import COHORT, STRUCTURES, digest, read, require, verify_hashes


def axial_section(original, predicted, labels):
    a = np.isin(original, labels)
    b = np.isin(predicted, labels)
    region = a | b
    require(region.any(), "整个结构在两侧均为空")
    z = int(np.argmax(region.sum(axis=(0, 1))))
    x, y = np.where(region[:, :, z])
    side = max(np.ptp(x), np.ptp(y)) + 19
    lower = np.asarray([(x.max() + x.min() - side) // 2, (y.max() + y.min() - side) // 2])
    lower = np.maximum(0, np.minimum(lower, np.array(region.shape[:2]) - side))
    patch = (slice(lower[0], lower[0] + side), slice(lower[1], lower[1] + side), z)
    return patch, np.where(a[patch], original[patch], 0), np.where(b[patch], predicted[patch], 0)


def render(subjects, gpu, native, scores, case, out):
    if out.exists():
        raise FileExistsError(out)
    score = read(scores / "stage" / f"{case}.json")
    gpu_case, cpu_case = gpu / "stage" / case, native / case
    require(score["mode"] == "stage" and score["same_host"] and score["case"] == int(case[4:]),
            "需要已核对的同机分段测试结果")
    require(digest(gpu_case / "candidate.json") == score["candidate_sha256"]
            and digest(cpu_case / "native.json") == score["reference_sha256"], "回执有变化")
    candidate = read(gpu_case / "candidate.json")
    reference = read(cpu_case / "native.json")
    verify_hashes(gpu_case, candidate["output_sha256"])
    norm = subjects / case / "mri/norm.mgz"
    require(digest(norm) == score["inputs"]["t1"], "T1 不匹配")
    source = nib.as_closest_canonical(nib.load(norm))
    background = np.asarray(source.dataobj)

    def on_grid(path):
        image = nib.as_closest_canonical(nib.load(path))
        require(source.shape == image.shape and np.allclose(source.affine, image.affine, atol=1e-4, rtol=0),
                "与参考网格不符")
        return np.asarray(image.dataobj).astype(np.int32)

    combined = on_grid(gpu_case / "subregions_native.nii.gz")
    catalog = read(COHORT)["canonical_label_metadata"]
    fig, axes = plt.subplots(4, 3, figsize=(8, 10))
    fig.subplots_adjust(left=.23, right=.98, top=.87, bottom=.045, wspace=.03, hspace=.12)
    fig.text(.04, .962, "FNIT    /    Subregion agreement", fontsize=19, weight="bold", color="#16344e")
    fig.text(.04, .925, f"ds000114    •    {case}    •    Shared recon-all inputs    •    RAS axial sections",
             fontsize=10, color="#49617a")
    for ax, title in zip(axes[0], ("FreeSurfer 8.2 CPU", "FNIT H200", "Label mismatch")):
        ax.set_title(title, fontsize=11, color="#16344e")
    titles = ["Brainstem", "Thalamus", "Left hippocampus\n+ amygdala", "Right hippocampus\n+ amygdala"]
    for row, (name, (folder, stem, _)) in enumerate(STRUCTURES.items()):
        verify_hashes(cpu_case / folder, reference["jobs"][folder]["output_sha256"])
        original = on_grid(cpu_case / folder / f"{stem}.FSvoxelSpace.mgz")
        if name.endswith("right"):
            original = np.where(original, original + 10000, original)
        labels = sorted(int(k) for k, v in catalog.items() if v["source"] == name)
        patch, a, b = axial_section(original, combined, labels)
        sub = [item["dice"] for item in score["native"]["rows"]
               if item["label"] in labels and item["dice"] is not None]
        axes[row, 0].text(-.08, .55, titles[row], ha="right", transform=axes[row, 0].transAxes,
                          va="center", fontsize=10, weight="bold", color="#16344e")
        axes[row, 0].text(-.08, .32, f"Dice {np.mean(sub):.4f}", ha="right", fontsize=10,
                          color="#49617a", transform=axes[row, 0].transAxes)
        for idx, ax in enumerate(axes[row]):
            ax.axis("off")
            ax.imshow(background[patch].T, cmap="gray", vmin=0, vmax=160, origin="lower", interpolation="nearest")
            if idx < 2:
                mask = (a, b)[idx]
                codes = np.where(mask, np.searchsorted(labels, mask) * .618 % 1, np.nan)
                ax.imshow(codes.T, cmap="turbo", vmin=0, vmax=1, origin="lower", alpha=.85, interpolation="nearest")
            else:
                ax.imshow(np.where(a != b, 1., np.nan).T, cmap=ListedColormap(["#ff863c"]),
                          origin="lower", interpolation="nearest")
    fig.text(.04, .015, "Dice is the 3D mean across nonempty labels. Orange marks disagreements on this slice.",
             fontsize=9, color="#49617a")
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="sub-01", choices=[f"sub-{i:02d}" for i in range(1, 11)])
    for item in ("subjects", "gpu", "native", "scores", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    render(**vars(parser.parse_args()))
