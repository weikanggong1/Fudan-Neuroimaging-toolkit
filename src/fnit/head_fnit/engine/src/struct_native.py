"""Use the verified FNIT APIs. Only the final table depends on cohort labels."""
import measurement_schema as ms
from pathlib import Path
import argparse
import json
from fnit.first import FNIT_first
from fnit.sienax import run_skull, run_tissue

def run(stage, anat, out, assets=None, resources=None):
    if stage == "first":
        volumes = FNIT_first(anat/"T1_brain.nii.gz", out, resources=resources)
        order = (10,49,11,50,12,51,13,52,17,53,18,54,26,58,16)
        values = {str(ms.number(136)+i): volumes[str(label)]["volume_mm3"] for i,label in enumerate(order)}
        (out/"idps.json").write_text(json.dumps(values, indent=2, allow_nan=False)+"\n")
    elif stage == "tissue":
        run_tissue(anat, assets, out)
    elif stage == "skull":
        run_skull(anat, assets, out, tissue=anat/"tissue/tissue.json")
    else:
        raise ValueError(stage)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("first","tissue","skull"))
    for name in ("anat","out","assets","resources"):
        parser.add_argument("--"+name, type=Path, required=name in ("anat","out"))
    run(**vars(parser.parse_args()))
