"""Build executable reference/candidate pairs. No reference calls in production FNIT."""
import json
from pathlib import Path
import shutil

import fnit
import nibabel as nib

from . import anatomy, registration


def build(name, inputs, out, device):
    if name == "FNIT_mri_robust_register":
        from . import robust
        return robust.build(name, inputs, out, device)
    if name in anatomy.NAMES:
        return anatomy.build(name, inputs, out, device)
    if name in {"FNIT_flirt", "FNIT_fnirt", "FNIT_mcflirt", "FNIT_invwarp",
                "FNIT_applywarp", "FNIT_convertwarp"}:
        return registration.build(name, inputs, out, device)
    if name in {"FNIT_bedpostx", "FNIT_probtrackx2"}:
        from . import tracking
        return tracking.build(name, inputs, out, device)
    if name == "FNIT_mmorf":
        from . import mmorf_pair
        return mmorf_pair.build(name, inputs, out, device)
    if name.startswith("FNIT_dictionary_learning"):
        from . import group
        return group.build(name, inputs, out, device)
    function = getattr(fnit, name)
    if name == "FNIT_fslmaths":
        a, b = out / "fnit.nii", out / "native.nii"
        ops = ["-Tmean", "-s", "2"]
        return (["fslmaths", inputs["bold"], *ops, b, "-odt", "float"],
                lambda: function(inputs["bold"], ops, a, device=device, output_dtype="float"),
                [("smoothed_mean", a, b, "image")])
    if name == "FNIT_dtifit":
        dwi, mask, bvec, bval = [inputs[k] for k in ("dwi", "b0_mask", "bvec", "bval")]
        argv = ["dtifit", "-k", dwi, "-m", mask, "-r", bvec, "-b", bval, "-o", out / "native"]

        def run():
            function(device=device).run(dwi, mask, bvec, bval, output_prefix=out / "fnit")

        return argv, run, [(m, out / f"fnit_{m}.nii.gz", out / f"native_{m}.nii.gz", "image", mask)
                           for m in ("FA", "MD", "L1", "L2", "L3", "S0")]
    if name == "FNIT_fslfast":
        # Shared stripped input is prepared before either timer starts.
        brain = out / "brain.nii"
        fnit.FNIT_SynthStrip(device=device)(inputs["t1"]).image.save(brain)
        outputs = {"seg": "hard_segmentation", "pveseg": "pve_segmentation",
                   "pve_0": "pve_csf", "pve_1": "pve_gm", "pve_2": "pve_wm",
                   "mixeltype": "mixel_type", "restore": "restored", "bias": "bias_field"}

        def run():
            result = function(device=device)(brain)
            for k, attr in outputs.items():
                nib.save(getattr(result, attr), out / f"fnit_{k}.nii")

        argv = ["fast", "-t", "1", "-n", "3", "-B", "-b", "-o", out / "native", brain]
        return argv, run, [(k, out / f"fnit_{k}.nii", out / f"native_{k}.nii",
                            "labels" if k in ("seg", "pveseg", "mixeltype") else "image")
                           for k in outputs]
    if name in ("FNIT_melodic", "FNIT_melodic_bids"):
        bold, mask = inputs["bold"], inputs["bold_mask"]
        if name.endswith("bids"):
            source = out / "source"
            raw = Path(inputs["raw_bold"])
            subject = raw.name.split("_")[0]
            folder = source / subject / "ses-test" / "func"
            folder.mkdir(parents=True)
            prefix = raw.name.removesuffix("_bold.nii.gz")
            bold = folder / f"{prefix}_desc-input_bold.nii.gz"
            mask = folder / f"{prefix}_desc-brain_mask.nii.gz"
            shutil.copyfile(raw, bold)
            nib.save(nib.load(inputs["bold_mask"]), mask)
            (source / "dataset_description.json").write_text(json.dumps({
                "Name": "FNIT benchmark inputs", "BIDSVersion": "1.10.0", "DatasetType": "derivative",
                "DatasetLinks": {"raw": str(raw.parents[3])}}))
            a = out / "fnit" / folder.relative_to(source) / f"{prefix}_desc-FNITMELODIC_components.nii.gz"

            def run():
                return function(source, out / "fnit", input_bold=bold, brain_mask=mask,
                                n_components=10, device=device)
        else:
            a = out / "fnit" / "ica_components_z.nii.gz"

            def run():
                return function(bold, mask, out / "fnit", n_components=10, device=device)

        argv = ["melodic", "-i", bold, "-m", mask, "-o", out / "native", "--nobet",
                "--tr=2.5", "-d", "10", "--nl=pow3", "--eps=0.001", "--maxit=500",
                "--seed=0", "--Ostats", "--mmthresh=0.5"]
        return argv, run, [("ica", a, out / "native/melodic_IC.nii.gz", "components", mask)]
    raise KeyError(name)
