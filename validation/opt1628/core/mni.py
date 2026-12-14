"""Extra full MNI 184-frame final-resampler check for an existing FNIT run."""
from pathlib import Path as P
from tempfile import TemporaryDirectory
import argparse
import json
import os
import time

import nibabel as nib
import numpy as np
import torch

import stages as ab
from fnit.flirt.coordinates import flirt_to_world_affine


def run():
    parser=argparse.ArgumentParser()
    for k in ('baseline','bids','surface','hcp','out'):
        parser.add_argument('--'+k, type=P, required=True)
    parser.add_argument('--case',type=int,required=True)
    args=ab.args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    ab.sources={}
    torch.set_num_threads(2)
    pair=ab.load_pair('fmri.end_to_end')
    sub=f'sub-{args.case:02d}'
    folder=args.surface/sub/'derivatives'/sub/'ses-test'/'func'
    source=ab.one(args.bids/sub/'ses-test/func','*_bold.nii.gz')
    tr=float(json.loads(source.with_name(source.name[:-7]+'.json').read_text())['RepetitionTime'])
    ref=ab.one(args.hcp/'fmriprep','*res-02_T1w.nii.gz')
    pull=ab.one(folder,'*from-MNI*desc-pull_xfm.nii.gz')
    motion=ab.one(folder,'*from-boldref_to-orig*xfm.npy')
    bbr=ab.one(folder,'*from-boldref_to-T1w*xfm.txt')
    epi_path=ab.one(folder,'*hmc_boldref.nii.gz')
    anat_path=ab.one(folder.parent/'anat','*brain_T1w.nii.gz')
    epi,anat=map(nib.load,[epi_path,anat_path])
    matrix=np.linalg.inv(flirt_to_world_affine(
        np.loadtxt(bbr),epi.affine,anat.affine,epi.shape[:3],anat.shape,
        epi.header.get_zooms()[:3],anat.header.get_zooms()[:3]))
    result=dict(case=args.case,sources=ab.sources,script=ab.digest(P(__file__)),
                inputs=[ab.digest(p)for p in [source,ref,pull,motion,bbr,epi_path,anat_path]],
                cpus=sorted(os.sched_getaffinity(0)),tr_seconds=tr)
    settings=dict(backend='fnirt',pre_affine_pull_ras=pull,motion_pull_world=np.load(motion),
                  interpolation='spline',boundary='grid-constant',coordinate_precision='fmriprep',
                  batch_size=8,device='cpu')
    with TemporaryDirectory(dir=args.out) as tmp:
        paths=[P(tmp)/f'{i}.nii.gz'for i in range(2)]
        # Alternate order across cases without changing the shared inputs.
        for i in ((0,1)if args.case%2 else(1,0)):
            t=time.perf_counter()
            pair[i]._resample_final_volume(source,ref,matrix,paths[i],**settings,
                                           **({'tr_seconds':tr}if i else {}))
            if not i:
                pair[i]._set_bold_tr(paths[i],tr)
            result[str(i)]=time.perf_counter()-t
            print(i,result[str(i)],flush=True)
        result.update(ab.compare_nifti(paths),identical_bytes=ab.digest(paths[0])==ab.digest(paths[1]))
        assert result['shape'][-1]==184
        (args.out/'measured.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
