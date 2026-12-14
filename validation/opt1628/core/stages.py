"""Compare three FNIT stages on existing ds000114 data. Never calls external tools."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, platform, sys, time
from pathlib import Path as P
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import torch

def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def load_pair(name):
    from importlib import import_module
    new = import_module("fnit."+name)
    old_source = args.baseline / "src" / "fnit" / (name.replace(".","/")+".py")
    private = new.__package__ + "._baseline_" + name.split(".")[-1]
    spec = importlib.util.spec_from_file_location(private, old_source)
    old = importlib.util.module_from_spec(spec)
    sys.modules[private] = old
    spec.loader.exec_module(old)
    sources[name] = [digest(old_source), digest(P(new.__file__))]
    return old, new

def one(root,pattern):
    (p,) = root.glob(pattern)
    return p

def compare_nifti(paths):
    a,b = (nib.load(p) for p in paths)
    assert a.shape==b.shape and a.get_data_dtype()==b.get_data_dtype()
    assert np.array_equal(a.affine,b.affine)
    assert a.header.binaryblock == b.header.binaryblock
    x,y=(np.asarray(q.dataobj) for q in [a,b])
    assert np.isfinite(x).all() and np.array_equal(x,y)
    return dict(shape=x.shape,unequal=0,header_identical=True)

def surface(case,folder,order):
    mni=one(folder,"*space-MNI*desc-preproc_bold.nii.gz")
    left,right=(one(folder,f"*hemi-{h}_*desc-preproc_bold.func.gii")for h in "LR")
    official_grid=one(folder,"*desc-preproc_bold.dtseries.nii")
    atlas=args.hcp/"global/templates/standard_mesh_atlases"
    roi=[atlas/f"{h}.atlasroi.32k_fs_LR.shape.gii" for h in "LR"]
    labels=one(args.hcp/'fmriprep',"*HCP_dseg.nii.gz")
    inputs=[mni,left,right,*roi,labels]
    result={'case':case,'input':[digest(p) for p in inputs],'order':order}
    with TemporaryDirectory(dir=args.out) as tmp:
        files=[P(tmp)/f'{i}.dtseries.nii' for i in range(2)]
        for i in order:
            t=time.perf_counter()
            pair[i].create_fmriprep_cifti(*inputs,files[i],parallel=True,cpu_threads=2)
            result[str(i)]=time.perf_counter()-t
        a,b,archived=[nib.load(p) for p in [*files,official_grid]]
        assert a.shape == b.shape == archived.shape == (184,91282)
        for dest in (b,archived):
            assert all(a.header.get_axis(j)==dest.header.get_axis(j) for j in (0,1))
            assert a.header.matrix.metadata==dest.header.matrix.metadata
            assert np.array_equal(np.asarray(a.dataobj),np.asarray(dest.dataobj))
        result.update(values=int(np.prod(a.shape)),unequal=0,axes_match=True,
                      identical_bytes=digest(files[0])==digest(files[1]))
    return result

def volume(case,folder,order):
    from fnit.flirt.coordinates import flirt_to_world_affine
    source=one(args.bids/f"sub-{case:02d}"/"ses-test/func","*_bold.nii.gz")
    boldref=one(folder,"*hmc_boldref.nii.gz")
    motion=one(folder,"*from-boldref_to-orig*xfm.npy")
    bbr=one(folder,"*from-boldref_to-T1w*xfm.txt")
    t1=one(folder.parent/"anat","*brain_T1w.nii.gz")
    pre=one(folder,"*space-T1w*desc-preproc_bold.nii.gz")
    epi,anat,saved=[nib.load(p)for p in (boldref,t1,pre)]
    tr=float(json.loads(source.with_name(source.name[:-7]+".json").read_text())["RepetitionTime"])
    world=flirt_to_world_affine(np.loadtxt(bbr),epi.affine,anat.affine,epi.shape[:3],anat.shape,epi.header.get_zooms()[:3],anat.header.get_zooms()[:3])
    params=dict(backend='fnirt' if case%2 else 'synthmorph',motion_pull_world=np.load(motion),
                interpolation='spline',boundary='grid-constant',coordinate_precision='fmriprep',batch_size=8,device='cpu')
    result={'case':case,'input':[digest(p) for p in (source,boldref,motion,bbr,t1,pre)],'order':order,'backend':params['backend']}
    with TemporaryDirectory(dir=args.out) as tmp:
        ref=P(tmp)/'reference.nii'
        nib.save(saved.slicer[:,:,:,0],ref)
        paths=[P(tmp)/f'{i}.nii.gz' for i in range(2)]
        for i in order:
            t=time.perf_counter()
            pair[i]._resample_final_volume(source,ref,np.linalg.inv(world),paths[i],**params,**({'tr_seconds':tr}if i else {}))
            if not i:
                pair[i]._set_bold_tr(paths[i],tr)
            result[str(i)]=time.perf_counter()-t
        result.update(compare_nifti(paths))
        head=nib.load(paths[1]).header
        assert head.get_xyzt_units()==('mm','sec') and np.isclose(head.get_zooms()[3],tr)
        result.update(tr=tr,identical_bytes=digest(paths[0])==digest(paths[1]))
    return result

@torch.inference_mode()
def anatomy(case,folder,order):
    root=args.connectome
    seg=root/f"ten/reference/sub-{case:02d}/mri/aparc+aseg.mgz"
    native=root/f"merged/cpu/sub-{case:02d}"
    info=json.loads((native/'timing.json').read_text())
    assert digest(seg)==info['input_sha256']
    refs=[native/(p+'.nii.gz') for p in ['five','interface','atlas']]
    result={'case':case,'order':order,'input':digest(seg),'refs':[digest(p) for p in refs]}
    image=nib.load(seg)
    x=torch.as_tensor(image.get_fdata(dtype=np.float32),device=args.device)
    torch.cuda.synchronize()
    for i in order:
        mod=pair[i]
        rec=[]
        torch.cuda.reset_peak_memory_stats()
        for _ in range(4):
            clock=[time.perf_counter()]
            five=mod.freesurfer_five_tissue(x)
            torch.cuda.synchronize();clock.append(time.perf_counter())
            interface=mod.gmwmi_from_five_tissue(five)
            torch.cuda.synchronize();clock.append(time.perf_counter())
            atlas=labels[i].fs_aparc_atlas(x)[0]
            torch.cuda.synchronize();clock.append(time.perf_counter())
            rec.append(np.diff(clock).tolist())
            if len(rec)<4:del five,interface,atlas
        result[str(i)]=np.median(rec[1:],axis=0).tolist()
        result[f'peak{i}']=torch.cuda.max_memory_allocated()
        result[f'reps{i}']=rec
        for src,path in zip((five,interface,atlas),refs):
            target=nib.load(path)
            assert np.allclose(target.affine,image.affine,atol=1e-4)
            assert np.array_equal(src.cpu().numpy(),np.asanyarray(target.dataobj)),path.name
        del five,interface,atlas
    result.update(unequal=0)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ['baseline','bids','surface','hcp','connectome','out']:
        parser.add_argument('--'+name,type=P,required=True)
    parser.add_argument('--stage',choices=['anatomy','surface','volume'],required=True)
    parser.add_argument('--cases',type=int,nargs='+',default=list(range(1,11)))
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    sources={}
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    info=dict(host=platform.node(),torch=str(torch.__version__),nibabel=nib.__version__,cpus=sorted(os.sched_getaffinity(0)),script=digest(P(__file__)))
    if args.stage=='anatomy':
        props=torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1.,20e9/props.total_memory))
        info.update(device=props.name,uuid=str(props.uuid))
        pair=load_pair('connectome.anatomy')
        labels=load_pair('connectome.freesurfer_subject')
    else:
        pair=load_pair('fmri.'+('surface_fmriprep' if args.stage=='surface' else 'end_to_end'))
    info.update(sources=sources)
    (args.out/'source.json').write_text(json.dumps(info,indent=2))
    for index,case in enumerate(args.cases):
        folder=args.surface/f"sub-{case:02d}"/"derivatives"/f"sub-{case:02d}"/"ses-test"/"func"
        row=globals()[args.stage](case,folder,[0,1]if index%2==0 else [1,0])
        assert row['unequal']==0
        (args.out/f"{case:02d}.json").write_text(json.dumps(row,indent=2))
        print(case,row['0'],row['1'],row.get('identical_bytes'),flush=True)
