"""Compare two isolated FNIT response modules on real DWI, fixed FA and saved MRtrix logs."""

import argparse
import hashlib
import importlib.util
import json
import re
import time
from pathlib import Path

import fnit.connectome.pipeline as p
import nibabel as nib
import numpy as np
import torch


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 23), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def numerical_control(image, mask):
    """Evaluate the same mathematical objective independently by direct sums."""
    data = image[mask & np.isfinite(image)].astype(np.float32)
    lo, hi = data.min(), data.max()
    mid = float(lo + hi) / 2
    trim = float(hi - lo) * 0.001
    a, b = float(lo) + trim, float(hi) - trim
    scale = 0.61803399
    x, y = (
        (mid, mid + (1 - scale) * (b - mid))
        if b - mid > mid - a
        else (mid - (1 - scale) * (mid - a), mid)
    )
    arr = data.astype("float64")
    avg, sd = arr.mean(), arr.std()

    def score(t):
        hot = arr > np.float32(t)
        q = hot.mean()
        if not 0 < q < 1 or not sd:
            return np.nan
        return np.float32(
            (arr[hot].sum() / len(arr) - q * avg) / (sd * np.sqrt(q * (1 - q)))
        )

    for _ in range(200):
        if b - a <= 0.01 * (abs(x) + abs(y)):
            return float(np.float32(x if score(x) > score(y) else y))
        if score(x) < score(y):
            a, x = x, y
            y = scale * x + (1 - scale) * b
        else:
            b, y = y, x
            x = scale * y + (1 - scale) * a
    raise ValueError("search did not converge")


def counts(log):
    rows = [
        list(map(int, re.findall(r"\d+", v.split("[", 1)[-1].split("]", 1)[0])))
        for v in log.splitlines()
        if " -> " in v and "[" in v and "]" in v
    ]
    assert len(rows) == 10
    sizes = [
        rows[2][1],
        rows[3][1],
        rows[3][2],
        rows[4][1],
        rows[5][1],
        rows[6][1],
        rows[8][1],
        rows[7][1],
    ]
    return dict(
        zip(
            (
                "crude_wm",
                "crude_gm",
                "crude_csf",
                "refined_wm",
                "refined_gm",
                "refined_csf",
                "voxels_gm",
                "voxels_csf",
            ),
            sizes,
        )
    )


def run(args, modules, i):
    dev = torch.device(args.device)
    s = f"case{i:02d}"
    out = args.output
    a = out / "pre" / s
    ref = out / "reference" / s
    row = json.loads(args.manifest.read_text())[i - 1]
    binding = out / "bindings" / s / "binding.json"
    base = json.loads(binding.read_text())
    dwi = (args.manifest.parent / row["dwi"]).resolve()
    checked = json.loads((a / "final.json").read_text())
    truth = json.loads((ref / "final.json").read_text())
    assert checked["binding"] == truth["binding"] == sha(binding)
    assert sha(a / "fa.nii") == checked["artifacts"]["fa.nii"]
    fa, affine = p._image(a / "fa.nii", dev)
    if args.stored_sdm:
        with np.load(args.stored_sdm / (s + ".npz")) as cached:
            assert str(cached["binding"]) == sha(binding)
            safe, sdm, grad, shell = (
                torch.as_tensor(cached[k], device=dev)
                for k in ["safe", "sdm", "grad", "shell"]
            )
    else:
        val, aff = p._image(dwi, dev)
        b, g = p._gradients(
            args.manifest.parent / row["bvals"],
            args.manifest.parent / row["bvecs"],
            val.shape[-1],
            aff,
            dev,
        )
        grad = torch.cat([g, b[:, None]], 1)
        _, _, shell, _ = p.mrtrix_shell_centres(grad)
        mask = p._scalar_on_grid(
            args.manifest.parent / row["brain_mask"], nib.load(dwi), dev, binary=True
        )
        _, safe, sdm = modules["before"].prepare_mrtrix_dhollander_sdm(
            val, grad, shell, mask
        )
        del val
    expected = counts((ref / "response.log").read_text())
    result = dict(case=i, reference=expected)
    all_masks = {}
    probes = {}

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    for key, m in modules.items():
        fun = m._mrtrix_optimal_threshold
        samples = []

        def tap(values, mask):
            value = fun(values, mask)
            samples.append((values, mask, value))
            return value

        m._mrtrix_optimal_threshold = tap
        try:
            masks = m.segment_mrtrix_dhollander(fa, sdm, safe)
        finally:
            m._mrtrix_optimal_threshold = fun
        assert len(samples) == 4
        observed = {k: int(v.sum().item()) for k, v in masks.items()}
        result[key] = dict(
            counts=observed,
            count_abs_error=sum(abs(observed[k] - expected[k]) for k in expected),
            thresholds=[float(t) for _, _, t in samples],
        )
        all_masks[key] = masks
        probes[key] = samples
    # Compare runtimes on the same four score maps, alternating the order.
    for m in modules.values():
        for values, mask, _ in probes["after"]:
            m._mrtrix_optimal_threshold(values, mask)
    elapsed = {k: [] for k in modules}
    for rep in range(6):
        for key in list(modules)[:: 1 if rep % 2 == 0 else -1]:
            t = sync()
            for values, mask, _ in probes["after"]:
                modules[key]._mrtrix_optimal_threshold(values, mask)
            elapsed[key].append(sync() - t)
    for key in modules:
        result[key]["seconds_four_thresholds"] = float(np.median(elapsed[key]))
    expect = [
        numerical_control(v.cpu().numpy(), m.cpu().numpy())
        for v, m, _ in probes["after"]
    ]
    result["direct_sum_max_abs"] = max(
        abs(x - y) for x, y in zip(expect, result["after"]["thresholds"])
    )
    result["mask_changes"] = {
        k: int((all_masks["before"][k] != all_masks["after"][k]).sum().item())
        for k in expected
    }
    if args.export_scores and i == args.mask_case:
        args.export_scores.mkdir(exist_ok=False, parents=True)
        for name, data in zip(("score", "use"), probes["after"][0][:2]):
            image = nib.Nifti1Image(data.float().cpu().numpy(), affine.cpu().numpy())
            nib.save(image, args.export_scores / (name + ".nii"))
    if args.independent_mask and i == args.mask_case:
        image = nib.load(args.independent_mask)
        assert image.shape == tuple(fa.shape) and np.allclose(
            image.affine, affine.cpu().numpy(), atol=1.0e-4
        )
        truth_mask = np.asarray(image.dataobj) > 0
        comparison = {}
        for key in modules:
            kept = probes[key][0][1].cpu().numpy()
            comparison[key] = int(
                ((truth_mask & kept) != all_masks[key]["crude_csf"].cpu().numpy()).sum()
            )
        result["independent_mask_mismatch"] = comparison
    if args.fit:
        assert sha(dwi) == base["files"]["dwi"]
        raw, _ = p._image(dwi, dev)
        for key, m in modules.items():
            for tissue in ["gm", "csf"]:
                y = (
                    m.estimate_mrtrix_selected_response(
                        raw,
                        grad,
                        shell,
                        all_masks[key]["voxels_" + tissue],
                        isotropic=True,
                    )
                    .cpu()
                    .numpy()
                    .ravel()
                )
                target = ref / (tissue + ".txt")
                assert sha(target) == truth["artifacts"][target.name]
                original = np.loadtxt(target).ravel()
                result[key][tissue + "_mae"] = float(np.mean(np.abs(y - original)))
                result[key][tissue + "_max_abs"] = float(np.max(np.abs(y - original)))
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ["before", "after", "manifest", "output", "report"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stored-sdm", type=Path)
    parser.add_argument("--independent-mask", type=Path)
    parser.add_argument("--mask-case", type=int)
    parser.add_argument("--export-scores", type=Path)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--cases", nargs="+", type=int)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable all data checks")
    if (args.independent_mask or args.export_scores) and not args.mask_case:
        parser.error(
            "Supply --mask-case for an independent mask or exported score images"
        )
    torch.set_num_threads(2)
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(
            min(0.90, 15e9 / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.backends.cuda.matmul.allow_tf32 = True
    modules = {key: module(getattr(args, key), key) for key in ["before", "after"]}
    results = dict(
        source={k: sha(getattr(args, k)) for k in modules}, device=args.device, cases=[]
    )
    for i in args.cases or range(1, len(json.loads(args.manifest.read_text())) + 1):
        row = run(args, modules, i)
        results["cases"].append(row)
        print(
            i,
            row["before"]["count_abs_error"],
            row["after"]["count_abs_error"],
            row["direct_sum_max_abs"],
            row.get("independent_mask_mismatch"),
            row["after"].get("gm_max_abs"),
            flush=True,
        )
    args.report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
