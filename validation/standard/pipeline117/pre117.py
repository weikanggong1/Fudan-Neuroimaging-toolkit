"""Compare the complete 117-frame pre-EDDY steps before EDDY completes."""
from pathlib import Path
import sys
import json

from validation.standard.anatomy import digest
from validation.standard.metrics import compare

base, candidate, reference, out = map(Path, sys.argv[1:])
gpu, cpu = base / candidate, base / reference
candidate_report = json.loads((gpu / "report.json").read_text())
reference_report = json.loads((cpu / "reference/pre_eddy.json").read_text())
if candidate_report["status"] != "complete" or reference_report["choices"]["AP_shape"] != [120, 120, 68, 117]:
    raise ValueError("Require complete raw input through mask generation")
if any(s["uses_gpu"] or s["returncode"] for s in reference_report["steps"]):
    raise ValueError("CPU subprocess failed or GPU was used")
scores = {}
for label, name, kind in [
        ("b0_input", "topup/B0_AP_PA.nii.gz", "image"),
        ("acquisition", "topup/acqparams.txt", "matrix"),
        ("field_hz", "topup/fieldmap_fout.nii.gz", "image"),
        ("corrected_b0", "topup/fieldmap_iout.nii.gz", "image"),
        ("mask", "eddy/nodif_brain_mask.nii.gz", "mask"),
        ("movement", "topup/fieldmap_out_movpar.txt", "topup_motion")]:
    a, b = gpu / "result" / name, cpu / "reference" / name
    if a.samefile(b):
        raise ValueError("Outputs must be independent")
    scores[label] = dict(compare(a, b, kind), candidate_sha256=digest(a), reference_sha256=digest(b))
    print(label, {k:v for k,v in scores[label].items() if k not in ("candidate_sha256","reference_sha256","shape","dtype")})
if any(scores[name]["max_abs"] > 1.e-7 for name in ("b0_input","acquisition")):
    raise ValueError("Different pre-EDDY inputs")
report = dict(scope="117 volumes through EDDY inputs only", case=candidate_report["case_id"],
              backend=candidate_report["registration_backend"], commit=candidate_report["source_commit_supplied"],
              candidate_steps={v["stage"]: v["seconds"] for v in candidate_report["stage_events"]
                               if v["stage"] in ("topup_and_b0_selection", "eddy_preparation")},
              reference_steps=reference_report["stages"], scores=scores)
with out.open("x") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
