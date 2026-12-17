"""Validate the independent six-map implementation on the same real inputs as registration."""
from pathlib import Path
import argparse
import json
import hashlib
import time
import torch
import nibabel as nb
import numpy as np
from fnit.dmri_pipeline.tbss_dti import FNIT_tbss_dti, MAPS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True,help="Root containing batch*/case/FNIT_dtifit/1")
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--expected",type=int,default=10)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(12345)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.cuda.set_per_process_memory_fraction(min(.95,7.65e9/torch.cuda.get_device_properties(0).total_memory))
    subjects=sorted(args.source.glob("batch*/*/FNIT_dtifit/1"))
    if len(subjects)!=args.expected or len({p.parents[1].name for p in subjects})!=len(subjects):
        raise ValueError("Wrong number of distinct cases")
    reference=args.assets/"FMRIB58_FA_1mm.nii.gz"
    skeleton=args.assets/"FMRIB58_FA-skeleton_1mm.nii.gz"
    target=args.assets/"MNI152_T1_2mm.nii.gz"
    for src in subjects:
        case=src.parents[1].name
        record=json.loads((src/"record.json").read_text())
        if record["stage"]!="complete" or record["subject"]!=case or record["function"]!="FNIT_dtifit":
            raise ValueError("Input provenance mismatch")
        maps={k:src/f"fnit_{k}.nii.gz" for k in MAPS}
        inputs={p.name:digest(p) for p in [*maps.values(),reference,skeleton,target]}
        dest=args.root/"native"/case
        if (dest/"receipt.json").is_file():
            if json.loads((dest/"receipt.json").read_text())["input_sha256"]!=inputs:
                raise ValueError("Input digest mismatch")
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start=time.perf_counter()
        result=FNIT_tbss_dti(maps,reference,skeleton,dest/"registration",reference_2mm=target)
        torch.cuda.synchronize()
        total=time.perf_counter()-start
        q=json.loads((dest/"registration/dti_report.json").read_text())
        assert result.qc["cuda_masks"] and result.qc["tensor_only"] and result.qc["oxford_roi"] and set(result.standard_maps)==set(MAPS)
        assert result.qc["fnirt"]["process_stages"]==[1,1,1,1,2,3]
        for key in maps:
            img=dest/"registration/voxel_2mm"/(key+".nii.gz")
            assert nb.load(img).shape==(91,109,91) and np.isfinite(np.asarray(nb.load(img).dataobj)).all()
            (dest/(key+"_2.nii.gz")).symlink_to(img.resolve())
        receipt=dict(subject=case,input_sha256=inputs,tbss_s=q["registration_and_skeleton_seconds"],
                     apply_s=q["voxel_2mm_seconds"],total_s=total,peak_bytes=q["peak_allocated_bytes"])
        (dest/"receipt.json").write_text(json.dumps(receipt,indent=2))
        print(case,total,q["peak_allocated_bytes"],flush=True)


if __name__=="__main__":
    main()
